import numpy as np
import scipy.sparse as sp
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import splu
from phph import _sparse
from phph.localstatespace import _localstatespace
from phph.queue import _queue


class _submatrices:
    """
    Derives the sub-matrices of the generator of the quasi-birth-death (QBD)
    process, for both the inhomogeneous part (levels below the number of servers)
    and the homogeneous part (levels from the number of servers and up), together
    with Neuts' matrix R. The states of a level are ordered with the arrival phase
    outermost, so every sub-matrix is built as Kronecker products of a matrix
    acting on the arrival phase and a matrix acting on the service states.

    The forward, backward and local matrices are sparse (scipy.sparse.csr_array):
    an arrival, a service completion or a phase change moves a state to only a few
    other states. CSR suits their uses, which are row slices, row sums and products
    with dense matrices, and the local matrix is converted to CSC when it is
    factorized with sparse LU. Neuts' matrix R and the matrices of the iterations
    that derive it are dense (np.array), since they fill in.
    """

    def __init__(self, queue: _queue) -> None:
        """
        Initializes the sub-matrices object.

        Args:
            queue (_queue): The queue the sub-matrices belong to.
        """
        self.queue = queue
        # the service states and their indices, by number of busy servers
        self.__servicestates = {}

    def createneutsmatrix(self, eps: float, method: str = "logred") -> None:
        """
        Derives Neuts' matrix R (in continuous time) and stores it in the attribute
        neutsmat. Assumes the forward, backward and local matrices have been derived.

        Args:
            eps (float): The convergence tolerance.
            method (str, default="logred"): The algorithm, "logred" (logarithmic
                reduction) or "stewart".

        Returns:
            None

        Raises:
            ValueError: If method is unknown.
            RuntimeError: If the algorithm does not converge.
        """

        if method == "logred":
            self.__logred(eps)
        elif method == "stewart":
            self.__stewart(eps)
        else:
            raise ValueError(f"method must be 'logred' or 'stewart', not {method!r}.")

    def createfundamentalmatrices(self) -> None:
        """
        Derives the forward, backward and local matrices of the homogeneous part of
        the state space.

        Returns:
            None
        """

        # create the local state space
        ls = _localstatespace(self.queue)
        ls.generatestatespace(self.queue.servers)

        self.createforwardmatrix(ls)
        self.createbackwardmatrix()
        self.createlocalmatrix()

    def createforwardmatrix(self, ls: _localstatespace) -> None:
        """
        Derives the matrix of forward transitions (arrivals) in the homogeneous part
        of the state space and stores it in the attribute forwardmat. An arrival
        restarts the arrival process and joins the queue, so the service states are
        unchanged: forwardmat = kron(t a, I), where a and t are the initial
        distribution and exit rates of the inter-arrival time distribution.

        Args:
            ls (_localstatespace): The local state space of the homogeneous levels.

        Returns:
            None
        """

        n = ls.servicespacesize(self.queue.servers)
        self.forwardmat = _sparse.kron(
            self.__arrivalrenewalmatrix(), _sparse.identity(n)
        )

    def createbackwardmatrix(self) -> None:
        """
        Derives the matrix of backward transitions (service completions) in the
        homogeneous part of the state space and stores it in the attribute
        backwardmat. A completion frees a server, which immediately starts serving
        the first customer in the queue, so backwardmat = kron(I, D U), where D
        holds the completions out of the service states with all servers busy and U
        the service starts that make all servers busy again.

        Returns:
            None
        """

        c = self.queue.servers
        replaceMat = self.__serviceendmatrix(c) @ self.__servicestartmatrix(c - 1)
        self.backwardmat = _sparse.kron(
            _sparse.identity(self.queue.nphasesarrival()), replaceMat
        )

    def createlocalmatrix(self) -> None:
        """
        Derives the matrix of local transitions (phase changes) in the homogeneous
        part of the state space and stores it in the attribute localmat. Assumes the
        forward and backward matrices have been derived.

        Returns:
            None
        """

        self.localmat = self.__localmatrix(
            self.queue.servers, self.forwardmat, self.backwardmat
        )

    def createforwardinhommatrix(self, i: int) -> sp.csr_array:
        """
        Returns the matrix of forward transitions from level i to level i+1 in the
        inhomogeneous part of the state space, kron(t a, U), where a and t are the
        initial distribution and exit rates of the inter-arrival time distribution
        and U holds the service starts of the arriving customer. Assumes i is less
        than the number of servers.

        Args:
            i (int): The level transitions start from.

        Returns:
            sp.csr_array: The forward transition rates (matrix).
        """

        return _sparse.kron(self.__arrivalrenewalmatrix(), self.__servicestartmatrix(i))

    def createbackwardinhommatrix(self, i: int) -> sp.csr_array:
        """
        Returns the matrix of backward transitions from level i to level i-1 in the
        inhomogeneous part of the state space, kron(I, D), where D holds the service
        completions out of the service states of level i. Assumes 0<i<=servers.

        Args:
            i (int): The level transitions start from.

        Returns:
            sp.csr_array: The backward transition rates (matrix).
        """

        return _sparse.kron(
            _sparse.identity(self.queue.nphasesarrival()), self.__serviceendmatrix(i)
        )

    def createlocalinhommatrix(
        self,
        i: int,
        forwardinhommat: sp.csr_array,
        backwardinhommat: sp.csr_array,
    ) -> sp.csr_array:
        """
        Returns the matrix of local transitions in level i of the inhomogeneous part
        of the state space. The diagonal makes the rows of the generator sum to zero,
        including the forward and backward transitions. Assumes i>0.

        Args:
            i (int): The level.
            forwardinhommat (sp.csr_array): The forward transitions out of level i.
            backwardinhommat (sp.csr_array): The backward transitions out of level i.

        Returns:
            sp.csr_array: The local transition rates (matrix).
        """

        return self.__localmatrix(i, forwardinhommat, backwardinhommat)

    def createcornermatrix(self) -> np.array:
        """
        Returns the sub-matrix in the lower right corner of the boundary part of the
        generator, i.e. the local matrix of the level equal to the number of servers
        with the levels above it folded in through Neuts' matrix. Assumes the local,
        backward and Neuts' matrices have been derived.

        Returns:
            np.array: The corner matrix (matrix).
        """
        corner = self.neutsmat @ self.backwardmat
        corner += _sparse.dense(self.localmat)
        return corner

    def __logred(self, eps: float, maxiter: int = 100) -> None:
        """
        Derives Neuts' matrix R using logarithmic reduction and stores it in the
        attribute neutsmat. Based on an implementation in Matlab by B. F. Nielsen.

        Args:
            eps (float): The convergence tolerance.
            maxiter (int, default=100): The maximum number of iterations.

        Returns:
            None

        Raises:
            RuntimeError: If the algorithm does not converge within maxiter
                iterations.

        References:
            Latouche, G., & Ramaswami, V. (1993). A logarithmic reduction algorithm
            for quasi-birth-death processes. Journal of Applied Probability, 30(3),
            650-674.
        """

        # initialization
        l = self.forwardmat.shape[0]
        Iden = np.identity(l)
        # the forward matrix is zero outside the columns J of the arrival phases an
        # arrival can start in, and so are B0 and Pi, as every product that gives
        # them ends in B0. Only their columns J are stored, as B0J and PiJ.
        J = _sparse.nonzerocols(self.forwardmat)
        if J.size == l:
            J = slice(None)
        # B0 = (-A1)^-1 A0 and B2 = (-A1)^-1 A2, with A1 factorized by sparse LU
        luLocal = splu(sp.csc_array(-self.localmat))
        B0J = luLocal.solve(_sparse.dense(self.forwardmat[:, J]))
        B2 = luLocal.solve(_sparse.dense(self.backwardmat))
        S = B2
        PiJ = B0J
        # run
        tol = 1
        nIter = 0
        while tol > eps and nIter < maxiter:
            nIter += 1
            # I - B0 B2 - B2 B0, where B2 B0 is zero outside the columns J
            localMatstar = Iden - np.matmul(B0J, B2[J, :])
            localMatstar[:, J] -= np.matmul(B2, B0J)
            # the columns J of B0^2, and B2^2
            forwardMatstarJ = np.matmul(B0J, B0J[J, :])
            backwardMatstar = np.matmul(B2, B2)
            luStar = lu_factor(localMatstar, check_finite=False)
            B0J = lu_solve(luStar, forwardMatstarJ, check_finite=False)
            B2 = lu_solve(luStar, backwardMatstar, check_finite=False)
            S = np.add(S, np.matmul(PiJ, B2[J, :]))
            PiJ = np.matmul(PiJ, B0J[J, :])
            # check convergence
            xtol = np.absolute(np.subtract(np.ones((l, 1)), S.sum(axis=1)))
            tol = xtol.max()
        # check convergence (a NaN tolerance also counts as not converged)
        if not tol <= eps:
            raise RuntimeError(
                f"Logarithmic reduction did not converge within {maxiter} "
                "iterations."
            )
        # derive the fundamental matrices
        Gmat = S
        Umat = self.forwardmat @ Gmat
        Umat += _sparse.dense(self.localmat)
        # R = A0 (-U)^-1, which is zero in the rows where A0 is
        self.neutsmat = _sparse.rightsolve(self.forwardmat, -Umat)

    def __stewart(self, eps: float, maxiter: int = 100000) -> None:
        """
        Derives Neuts' matrix R by successive substitution and stores it in the
        variable neutsmat. The iterations stop when the residual A0 + R A1 + R^2 A2
        is below eps, where A0, A1 and A2 are the forward, local and backward
        matrices.

        Args:
            eps (float): The convergence tolerance.
            maxiter (int, default=100000): The maximum number of iterations.

        Returns:
            None

        Raises:
            RuntimeError: If the algorithm does not converge within maxiter
                iterations.

        References:
            Stewart, W. J. (2009). Probability, Markov Chains, Queues, and
            Simulation. Princeton University Press.
        """

        # A0 A1^-1 and A2 A1^-1, with A1 factorized by sparse LU
        V = _sparse.rightsolve(self.forwardmat, self.localmat)
        W = _sparse.rightsolve(self.backwardmat, self.localmat)
        forwardDense = _sparse.dense(self.forwardmat)
        # the local and backward matrices in the format for the products below
        localMat = _sparse.forproducts(self.localmat)
        backwardMat = _sparse.forproducts(self.backwardmat)

        l = self.forwardmat.shape[0]
        self.neutsmat = np.zeros((l, l))
        squareMat = np.zeros((l, l))

        # the residual at R = 0 is A0
        tol = np.linalg.norm(forwardDense, 1)
        nIter = 0
        while tol > eps and nIter < maxiter:
            nIter += 1
            # R = -V - R^2 W
            self.neutsmat = np.subtract(-V, np.matmul(squareMat, W))
            squareMat = np.matmul(self.neutsmat, self.neutsmat)
            # residual A0 + R A1 + R^2 A2
            residual = forwardDense + self.neutsmat @ localMat + squareMat @ backwardMat
            tol = np.linalg.norm(residual, 1)
        # check convergence (a NaN tolerance also counts as not converged)
        if not tol <= eps:
            raise RuntimeError(
                f"Successive substitution did not converge within {maxiter} "
                "iterations."
            )

    def __localmatrix(
        self, l: int, forwardmat: sp.csr_array, backwardmat: sp.csr_array
    ) -> sp.csr_array:
        """
        Returns the matrix of local transitions in level l, kron(T, I) + kron(I, P),
        where T holds the off-diagonal of the generator of the inter-arrival time
        distribution and P the phase changes of the busy servers. The diagonal makes
        the rows of the generator sum to zero, including the forward and backward
        transitions.

        Args:
            l (int): The level.
            forwardmat (sp.csr_array): The forward transitions out of level l.
            backwardmat (sp.csr_array): The backward transitions out of level l.

        Returns:
            sp.csr_array: The local transition rates (matrix).
        """

        arrivalGen = np.asarray(self.queue.arrivalphgen, dtype=float)
        arrivalChange = arrivalGen - np.diag(np.diag(arrivalGen))
        phaseMat = self.__servicephasematrix(l)
        mat = _sparse.kron(
            arrivalChange, _sparse.identity(phaseMat.shape[0])
        ) + _sparse.kron(_sparse.identity(arrivalGen.shape[0]), phaseMat)
        # diagonal changes (the diagonal of mat is zero)
        sm = (
            _sparse.rowsums(mat)
            + _sparse.rowsums(forwardmat)
            + _sparse.rowsums(backwardmat)
        )
        return _sparse.csr(mat + _sparse.diagonal(-sm))

    def __arrivalrenewalmatrix(self) -> np.array:
        """
        Returns the arrival phase transitions at an arrival, t a, where a and t are
        the initial distribution and exit rates of the inter-arrival time
        distribution.

        Returns:
            np.array: The arrival phase transition rates (matrix).
        """

        return np.outer(
            np.asarray(self.queue.arrivalexitrates, dtype=float),
            np.asarray(self.queue.arrivalinitdist, dtype=float),
        )

    def __servicestateindex(self, l: int) -> tuple:
        """
        Returns the service states at level l, in the order of
        _localstatespace.servicestatespace, together with the index of each state.
        The states are derived once for each number of busy servers.

        Args:
            l (int): The level, i.e. the number of customers in the system.

        Returns:
            tuple: The service states (list of tuples with the number of busy
                servers in each service phase) and a dictionary mapping each state
                to its index.
        """

        n = min(l, self.queue.servers)
        if n not in self.__servicestates:
            ls = _localstatespace(self.queue)
            states = [tuple(int(k) for k in s) for s in ls.servicestatespace(n)]
            index = {s: idx for idx, s in enumerate(states)}
            self.__servicestates[n] = (states, index)
        return self.__servicestates[n]

    def __servicestartmatrix(self, l: int) -> sp.csr_array:
        """
        Returns the service state transitions when a customer arriving at level l
        starts service, i.e. an idle server becomes busy in service phase k with
        probability b_k, where b is the initial distribution of the service time
        distribution. Assumes l is less than the number of servers.

        Args:
            l (int): The level before the service start.

        Returns:
            sp.csr_array: The transition probabilities from the service states of level
                l to those of level l+1 (matrix).
        """

        statesFrom, _ = self.__servicestateindex(l)
        statesTo, indexTo = self.__servicestateindex(l + 1)
        b = np.asarray(self.queue.serviceinitdist, dtype=float).reshape(-1)
        rows, cols, vals = [], [], []
        for idx, s in enumerate(statesFrom):
            for k in range(len(s)):
                if b[k] != 0:
                    s2 = list(s)
                    s2[k] += 1
                    rows.append(idx)
                    cols.append(indexTo[tuple(s2)])
                    vals.append(b[k])
        return sp.csr_array(
            (vals, (rows, cols)), shape=(len(statesFrom), len(statesTo))
        )

    def __serviceendmatrix(self, l: int) -> sp.csr_array:
        """
        Returns the service state transitions when a customer at level l completes
        service, i.e. one of the s_k busy servers in service phase k becomes idle at
        rate s_k t_k, where t holds the exit rates of the service time distribution.
        Assumes 0<l<=servers.

        Args:
            l (int): The level before the service completion.

        Returns:
            sp.csr_array: The transition rates from the service states of level l to
                those of level l-1 (matrix).
        """

        statesFrom, _ = self.__servicestateindex(l)
        statesTo, indexTo = self.__servicestateindex(l - 1)
        t = np.asarray(self.queue.serviceexitrates, dtype=float).reshape(-1)
        rows, cols, vals = [], [], []
        for idx, s in enumerate(statesFrom):
            for k in range(len(s)):
                if s[k] > 0 and t[k] != 0:
                    s2 = list(s)
                    s2[k] -= 1
                    rows.append(idx)
                    cols.append(indexTo[tuple(s2)])
                    vals.append(s[k] * t[k])
        return sp.csr_array(
            (vals, (rows, cols)), shape=(len(statesFrom), len(statesTo))
        )

    def __servicephasematrix(self, l: int) -> sp.csr_array:
        """
        Returns the service state transitions at level l when a busy server changes
        service phase, i.e. one of the s_k busy servers in phase k moves to phase j
        at rate s_k S_kj, where S is the generator of the service time distribution.
        The diagonal is zero.

        Args:
            l (int): The level.

        Returns:
            sp.csr_array: The phase change rates (matrix).
        """

        states, index = self.__servicestateindex(l)
        serviceGen = np.asarray(self.queue.servicephgen, dtype=float)
        rows, cols, vals = [], [], []
        for idx, s in enumerate(states):
            for k in range(len(s)):
                if s[k] > 0:
                    for j in range(len(s)):
                        if j != k and serviceGen[k, j] != 0:
                            s2 = list(s)
                            s2[k] -= 1
                            s2[j] += 1
                            rows.append(idx)
                            cols.append(index[tuple(s2)])
                            vals.append(s[k] * serviceGen[k, j])
        return sp.csr_array((vals, (rows, cols)), shape=(len(states), len(states)))

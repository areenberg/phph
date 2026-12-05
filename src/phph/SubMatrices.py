import numpy as np
from phph.LocalStateSpace import LocalStateSpace
from phph.Queue import Queue


class SubMatrices:
    """
    Derives the sub-matrices of the generator of the quasi-birth-death (QBD)
    process, for both the inhomogeneous part (levels below the number of servers)
    and the homogeneous part (levels from the number of servers and up), together
    with Neuts' matrix R. The states of a level are ordered with the arrival phase
    outermost, so every sub-matrix is built as Kronecker products of a matrix
    acting on the arrival phase and a matrix acting on the service states.
    """

    def __init__(self, queue: Queue) -> None:
        """
        Initializes the sub-matrices object.

        Args:
            queue (Queue): The queue the sub-matrices belong to.
        """
        self.queue = queue
        # the service states and their indices, by number of busy servers
        self.serviceStates = {}

    def createNeutsMatrix(self, eps: float, method: str = "logred") -> None:
        """
        Derives Neuts' matrix R (in continuous time) and stores it in the attribute
        neutsMat. Assumes the forward, backward and local matrices have been derived.

        Args:
            eps (float): The convergence tolerance.
            method (str, default="logred"): The algorithm, "logred" (logarithmic
                reduction) or "stewart".

        Returns:
            None
        """

        if method == "logred":
            self.logRed(eps)
        elif method == "stewart":
            self.stewart(eps)

    def logRed(self, eps: float, maxIter: int = 100) -> None:
        """
        Derives Neuts' matrix R using logarithmic reduction and stores it in the
        attribute neutsMat. Based on an implementation in Matlab by B. F. Nielsen.

        Args:
            eps (float): The convergence tolerance.
            maxIter (int, default=100): The maximum number of iterations.

        Returns:
            None

        References:
            Latouche, G., & Ramaswami, V. (1993). A logarithmic reduction algorithm
            for quasi-birth-death processes. Journal of Applied Probability, 30(3),
            650-674.
        """

        # initialization
        l = self.forwardMat.shape[0]
        Iden = np.identity(l)
        B0 = np.matmul(np.linalg.inv(-self.localMat), self.forwardMat)
        B2 = np.matmul(np.linalg.inv(-self.localMat), self.backwardMat)
        S = B2
        Pi = B0
        # run
        tol = 1
        nIter = 0
        while tol > eps and nIter < maxIter:
            nIter += 1
            localMatstar = Iden - np.matmul(B0, B2) - np.matmul(B2, B0)
            forwardMatstar = np.linalg.matrix_power(B0, 2)
            backwardMatstar = np.linalg.matrix_power(B2, 2)
            B0 = np.matmul(np.linalg.inv(localMatstar), forwardMatstar)
            B2 = np.matmul(np.linalg.inv(localMatstar), backwardMatstar)
            S = np.add(S, np.matmul(Pi, B2))
            Pi = np.matmul(Pi, B0)
            # check convergence
            xtol = np.absolute(np.subtract(np.ones((l, 1)), S.sum(axis=1)))
            tol = xtol.max()
        # check convergence (a NaN tolerance also counts as not converged)
        self.neutsConverged = bool(tol <= eps)
        if not self.neutsConverged:
            print(
                "Error: Logarithmic reduction did not converge within",
                maxIter,
                "iterations.",
            )
            self.neutsMat = np.full((l, l), np.nan)
            return
        # derive the fundamental matrices
        Gmat = S
        Umat = np.add(self.localMat, np.matmul(self.forwardMat, Gmat))
        self.neutsMat = np.matmul(self.forwardMat, np.linalg.inv(-Umat))

    def stewart(self, eps: float, maxIter: int = 100000) -> None:
        """
        Derives Neuts' matrix R by successive substitution and stores it in the
        variable neutsMat. The iterations stop when the residual A0 + R A1 + R^2 A2
        is below eps, where A0, A1 and A2 are the forward, local and backward
        matrices.

        Args:
            eps (float): The convergence tolerance.
            maxIter (int, default=100000): The maximum number of iterations.

        Returns:
            None

        References:
            Stewart, W. J. (2009). Probability, Markov Chains, Queues, and
            Simulation. Princeton University Press.
        """

        V = np.matmul(self.forwardMat, np.linalg.inv(self.localMat))
        W = np.matmul(self.backwardMat, np.linalg.inv(self.localMat))

        l = self.forwardMat.shape[0]
        self.neutsMat = np.zeros((l, l))
        squareMat = np.zeros((l, l))

        # the residual at R = 0 is A0
        tol = np.linalg.norm(self.forwardMat, 1)
        nIter = 0
        while tol > eps and nIter < maxIter:
            nIter += 1
            # R = -V - R^2 W
            self.neutsMat = np.subtract(-V, np.matmul(squareMat, W))
            squareMat = np.matmul(self.neutsMat, self.neutsMat)
            # residual A0 + R A1 + R^2 A2
            residual = (
                self.forwardMat
                + np.matmul(self.neutsMat, self.localMat)
                + np.matmul(squareMat, self.backwardMat)
            )
            tol = np.linalg.norm(residual, 1)
        # check convergence (a NaN tolerance also counts as not converged)
        self.neutsConverged = bool(tol <= eps)
        if not self.neutsConverged:
            print(
                "Error: Successive substitution did not converge within",
                maxIter,
                "iterations.",
            )
            self.neutsMat = np.full((l, l), np.nan)

    def createFundamentalMatrices(self) -> None:
        """
        Derives the forward, backward and local matrices of the homogeneous part of
        the state space.

        Returns:
            None
        """

        # create the local state space
        ls = LocalStateSpace(self.queue)
        ls.generateStateSpace(self.queue.servers)

        self.createForwardMatrix(ls)
        self.createBackwardMatrix(ls)
        self.createLocalMatrix(ls)

    def createForwardMatrix(self, ls: LocalStateSpace) -> None:
        """
        Derives the matrix of forward transitions (arrivals) in the homogeneous part
        of the state space and stores it in the attribute forwardMat. An arrival
        restarts the arrival process and joins the queue, so the service states are
        unchanged: forwardMat = kron(t a, I), where a and t are the initial
        distribution and exit rates of the inter-arrival time distribution.

        Args:
            ls (LocalStateSpace): The local state space of the homogeneous levels.

        Returns:
            None
        """

        n = ls.serviceSpaceSize(self.queue.servers)
        self.forwardMat = np.kron(self.__arrivalRenewalMatrix(), np.identity(n))

    def createBackwardMatrix(self, ls: LocalStateSpace) -> None:
        """
        Derives the matrix of backward transitions (service completions) in the
        homogeneous part of the state space and stores it in the attribute
        backwardMat. A completion frees a server, which immediately starts serving
        the first customer in the queue, so backwardMat = kron(I, D U), where D
        holds the completions out of the service states with all servers busy and U
        the service starts that make all servers busy again.

        Args:
            ls (LocalStateSpace): The local state space of the homogeneous levels.

        Returns:
            None
        """

        c = self.queue.servers
        replaceMat = np.matmul(
            self.__serviceEndMatrix(c), self.__serviceStartMatrix(c - 1)
        )
        self.backwardMat = np.kron(np.identity(self.queue.nPhasesArrival()), replaceMat)

    def createLocalMatrix(self, ls: LocalStateSpace) -> None:
        """
        Derives the matrix of local transitions (phase changes) in the homogeneous
        part of the state space and stores it in the attribute localMat. Assumes the
        forward and backward matrices have been derived.

        Args:
            ls (LocalStateSpace): The local state space of the homogeneous levels.

        Returns:
            None
        """

        self.localMat = self.__localMatrix(
            self.queue.servers, self.forwardMat, self.backwardMat
        )

    def createForwardInhomMatrix(self, i: int, j: int) -> np.array:
        """
        Returns the matrix of forward transitions from level i to level j in the
        inhomogeneous part of the state space, kron(t a, U), where a and t are the
        initial distribution and exit rates of the inter-arrival time distribution
        and U holds the service starts of the arriving customer. Assumes j=i+1 and
        i is less than the number of servers.

        Args:
            i (int): The level transitions start from.
            j (int): The level transitions end in.

        Returns:
            np.array: The forward transition rates (matrix).
        """

        return np.kron(self.__arrivalRenewalMatrix(), self.__serviceStartMatrix(i))

    def createBackwardInhomMatrix(self, i: int, j: int) -> np.array:
        """
        Returns the matrix of backward transitions from level i to level j in the
        inhomogeneous part of the state space, kron(I, D), where D holds the service
        completions out of the service states of level i. Assumes j=i-1 and
        0<i<=servers.

        Args:
            i (int): The level transitions start from.
            j (int): The level transitions end in.

        Returns:
            np.array: The backward transition rates (matrix).
        """

        return np.kron(
            np.identity(self.queue.nPhasesArrival()), self.__serviceEndMatrix(i)
        )

    def createLocalInhomMatrix(
        self,
        i: int,
        forwardInhomMat: np.array,
        backwardInhomMat: np.array,
    ) -> np.array:
        """
        Returns the matrix of local transitions in level i of the inhomogeneous part
        of the state space. The diagonal makes the rows of the generator sum to zero,
        including the forward and backward transitions. Assumes i>0.

        Args:
            i (int): The level.
            forwardInhomMat (np.array): The forward transitions out of level i.
            backwardInhomMat (np.array): The backward transitions out of level i.

        Returns:
            np.array: The local transition rates (matrix).
        """

        return self.__localMatrix(i, forwardInhomMat, backwardInhomMat)

    def createCornerMatrix(self) -> np.array:
        """
        Returns the sub-matrix in the lower right corner of the boundary part of the
        generator, i.e. the local matrix of the level equal to the number of servers
        with the levels above it folded in through Neuts' matrix. Assumes the local,
        backward and Neuts' matrices have been derived.

        Returns:
            np.array: The corner matrix (matrix).
        """
        return np.add(self.localMat, np.matmul(self.neutsMat, self.backwardMat))

    def __localMatrix(
        self, l: int, forwardMat: np.array, backwardMat: np.array
    ) -> np.array:
        """
        Returns the matrix of local transitions in level l, kron(T, I) + kron(I, P),
        where T holds the off-diagonal of the generator of the inter-arrival time
        distribution and P the phase changes of the busy servers. The diagonal makes
        the rows of the generator sum to zero, including the forward and backward
        transitions.

        Args:
            l (int): The level.
            forwardMat (np.array): The forward transitions out of level l.
            backwardMat (np.array): The backward transitions out of level l.

        Returns:
            np.array: The local transition rates (matrix).
        """

        arrivalGen = np.asarray(self.queue.arrivalGenerator, dtype=float)
        arrivalChange = arrivalGen - np.diag(np.diag(arrivalGen))
        phaseMat = self.__servicePhaseMatrix(l)
        mat = np.kron(arrivalChange, np.identity(phaseMat.shape[0])) + np.kron(
            np.identity(arrivalGen.shape[0]), phaseMat
        )
        # diagonal changes
        sm = (
            np.sum(mat, axis=1)
            + np.sum(np.asarray(forwardMat), axis=1)
            + np.sum(np.asarray(backwardMat), axis=1)
        )
        np.fill_diagonal(mat, -sm)
        return mat

    def __arrivalRenewalMatrix(self) -> np.array:
        """
        Returns the arrival phase transitions at an arrival, t a, where a and t are
        the initial distribution and exit rates of the inter-arrival time
        distribution.

        Returns:
            np.array: The arrival phase transition rates (matrix).
        """

        return np.outer(
            np.asarray(self.queue.arrivalExitRates, dtype=float),
            np.asarray(self.queue.arrivalInitDistribution, dtype=float),
        )

    def __serviceStateIndex(self, l: int) -> tuple:
        """
        Returns the service states at level l, in the order of
        LocalStateSpace.serviceStateSpace, together with the index of each state.
        The states are derived once for each number of busy servers.

        Args:
            l (int): The level, i.e. the number of customers in the system.

        Returns:
            tuple: The service states (list of tuples with the number of busy
                servers in each service phase) and a dictionary mapping each state
                to its index.
        """

        n = min(l, self.queue.servers)
        if n not in self.serviceStates:
            ls = LocalStateSpace(self.queue)
            states = [tuple(int(k) for k in s) for s in ls.serviceStateSpace(n)]
            index = {s: idx for idx, s in enumerate(states)}
            self.serviceStates[n] = (states, index)
        return self.serviceStates[n]

    def __serviceStartMatrix(self, l: int) -> np.array:
        """
        Returns the service state transitions when a customer arriving at level l
        starts service, i.e. an idle server becomes busy in service phase k with
        probability b_k, where b is the initial distribution of the service time
        distribution. Assumes l is less than the number of servers.

        Args:
            l (int): The level before the service start.

        Returns:
            np.array: The transition probabilities from the service states of level
                l to those of level l+1 (matrix).
        """

        statesFrom, _ = self.__serviceStateIndex(l)
        statesTo, indexTo = self.__serviceStateIndex(l + 1)
        b = np.asarray(self.queue.serviceInitDistribution, dtype=float).reshape(-1)
        mat = np.zeros((len(statesFrom), len(statesTo)))
        for idx, s in enumerate(statesFrom):
            for k in range(len(s)):
                s2 = list(s)
                s2[k] += 1
                mat[idx, indexTo[tuple(s2)]] = b[k]
        return mat

    def __serviceEndMatrix(self, l: int) -> np.array:
        """
        Returns the service state transitions when a customer at level l completes
        service, i.e. one of the s_k busy servers in service phase k becomes idle at
        rate s_k t_k, where t holds the exit rates of the service time distribution.
        Assumes 0<l<=servers.

        Args:
            l (int): The level before the service completion.

        Returns:
            np.array: The transition rates from the service states of level l to
                those of level l-1 (matrix).
        """

        statesFrom, _ = self.__serviceStateIndex(l)
        statesTo, indexTo = self.__serviceStateIndex(l - 1)
        t = np.asarray(self.queue.serviceExitRates, dtype=float).reshape(-1)
        mat = np.zeros((len(statesFrom), len(statesTo)))
        for idx, s in enumerate(statesFrom):
            for k in range(len(s)):
                if s[k] > 0:
                    s2 = list(s)
                    s2[k] -= 1
                    mat[idx, indexTo[tuple(s2)]] = s[k] * t[k]
        return mat

    def __servicePhaseMatrix(self, l: int) -> np.array:
        """
        Returns the service state transitions at level l when a busy server changes
        service phase, i.e. one of the s_k busy servers in phase k moves to phase j
        at rate s_k S_kj, where S is the generator of the service time distribution.
        The diagonal is zero.

        Args:
            l (int): The level.

        Returns:
            np.array: The phase change rates (matrix).
        """

        states, index = self.__serviceStateIndex(l)
        serviceGen = np.asarray(self.queue.serviceGenerator, dtype=float)
        mat = np.zeros((len(states), len(states)))
        for idx, s in enumerate(states):
            for k in range(len(s)):
                if s[k] > 0:
                    for j in range(len(s)):
                        if j != k and serviceGen[k, j] != 0:
                            s2 = list(s)
                            s2[k] -= 1
                            s2[j] += 1
                            mat[idx, index[tuple(s2)]] = s[k] * serviceGen[k, j]
        return mat

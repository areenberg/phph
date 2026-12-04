import numpy as np
from phph.LocalStateSpace import LocalStateSpace
from phph.Queue import Queue


class SubMatrices:
    """
    Derives the sub-matrices of the generator of the quasi-birth-death (QBD)
    process, for both the inhomogeneous part (levels below the number of servers)
    and the homogeneous part (levels from the number of servers and up), together
    with Neuts' matrix R.
    """

    def __init__(self, queue: Queue) -> None:
        """
        Initializes the sub-matrices object.

        Args:
            queue (Queue): The queue the sub-matrices belong to.
        """
        self.queue = queue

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

    def logRed(self, eps: float) -> None:
        """
        Derives Neuts' matrix R using logarithmic reduction and stores it in the
        attribute neutsMat. Based on an implementation in Matlab by B. F. Nielsen.

        Args:
            eps (float): The convergence tolerance.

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
        while tol > eps:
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
        # derive the fundamental matrices
        Gmat = S
        Umat = np.add(self.localMat, np.matmul(self.forwardMat, Gmat))
        self.neutsMat = np.matmul(self.forwardMat, np.linalg.inv(-Umat))

    def stewart(self, eps: float) -> None:
        """
        Derives Neuts' matrix R by successive substitution and stores it in the
        variable neutsMat.

        Args:
            eps (float): The convergence tolerance.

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
        Rbis = np.subtract(-V, np.matmul(np.matmul(self.neutsMat, self.neutsMat), W))

        while np.linalg.norm(np.subtract(self.neutsMat, Rbis), 1) > eps:
            self.neutsMat = np.copy(Rbis)
            Rbis = np.subtract(
                -V, np.matmul(np.matmul(self.neutsMat, self.neutsMat), W)
            )
        self.neutsMat = np.copy(Rbis)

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
        of the state space and stores it in the attribute forwardMat.

        Args:
            ls (LocalStateSpace): The local state space of the homogeneous levels.

        Returns:
            None
        """

        l = len(ls.stateSpace)
        d = (l, l)
        self.forwardMat = np.zeros(d)

        for sidx in range(l):
            for jidx in range(l):
                if sidx == jidx:
                    self.forwardMat[sidx, jidx] = (
                        self.queue.arrivalExitRates[ls.stateSpace[sidx][1], 0]
                        * self.queue.arrivalInitDistribution[0, ls.stateSpace[sidx][1]]
                    )
                elif np.array_equal(ls.stateSpace[sidx][0], ls.stateSpace[jidx][0]):
                    self.forwardMat[sidx, jidx] = (
                        self.queue.arrivalExitRates[ls.stateSpace[sidx][1], 0]
                        * self.queue.arrivalInitDistribution[0, ls.stateSpace[jidx][1]]
                    )

    def createBackwardMatrix(self, ls: LocalStateSpace) -> None:
        """
        Derives the matrix of backward transitions (service completions) in the
        homogeneous part of the state space and stores it in the attribute
        backwardMat.

        Args:
            ls (LocalStateSpace): The local state space of the homogeneous levels.

        Returns:
            None
        """

        l = len(ls.stateSpace)
        d = (l, l)
        self.backwardMat = np.zeros(d)

        for sidx in range(l):
            for jidx in range(l):
                sj = ls.serviceJumpOne(ls.stateSpace[sidx], ls.stateSpace[jidx])
                if sidx == jidx:
                    sp = ls.stateSpace[sidx][0]
                    nz = np.nonzero(sp)[0]
                    for i in nz:
                        self.backwardMat[sidx, jidx] += (
                            sp[i]
                            * self.queue.serviceExitRates[i, 0]
                            * self.queue.serviceInitDistribution[0, i]
                        )
                elif sj[0] != -1 and sj[1] != -1:
                    sp = ls.stateSpace[sidx][0]
                    self.backwardMat[sidx, jidx] = (
                        sp[sj[0]]
                        * self.queue.serviceExitRates[sj[0], 0]
                        * self.queue.serviceInitDistribution[0, sj[1]]
                    )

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

        l = len(ls.stateSpace)
        d = (l, l)
        self.localMat = np.zeros(d)

        # off-diagonal changes
        for sidx in range(l):
            for jidx in range(l):
                if sidx != jidx:
                    if np.array_equal(
                        ls.stateSpace[sidx][0], ls.stateSpace[jidx][0]
                    ):  # arrival change
                        aj = ls.arrivalJumpOne(ls.stateSpace[sidx], ls.stateSpace[jidx])
                        self.localMat[sidx, jidx] = self.queue.arrivalGenerator[
                            aj[0], aj[1]
                        ]
                    elif (
                        ls.stateSpace[sidx][1] == ls.stateSpace[jidx][1]
                    ):  # service change
                        sj = ls.serviceJumpOne(ls.stateSpace[sidx], ls.stateSpace[jidx])
                        if sj[0] != -1 and sj[1] != -1:  # feasible jump
                            sp = ls.stateSpace[sidx][0]
                            self.localMat[sidx, jidx] = (
                                sp[sj[0]] * self.queue.serviceGenerator[sj[0], sj[1]]
                            )
        # diagonal changes
        sm = (
            np.sum(self.localMat, axis=1)
            + np.sum(self.forwardMat, axis=1)
            + np.sum(self.backwardMat, axis=1)
        )
        for sidx in range(l):
            self.localMat[sidx, sidx] = -sm[sidx]

    def createForwardInhomMatrix(self, i: int, j: int) -> np.array:
        """
        Returns the matrix of forward transitions from level i to level j in the
        inhomogeneous part of the state space. Assumes i<j.

        Args:
            i (int): The level transitions start from.
            j (int): The level transitions end in.

        Returns:
            np.array: The forward transition rates (matrix).
        """
        ls_i = LocalStateSpace(self.queue)
        ls_j = LocalStateSpace(self.queue)
        ls_i.generateStateSpace(i)
        ls_j.generateStateSpace(j)

        l_i = len(ls_i.stateSpace)
        l_j = len(ls_j.stateSpace)
        d = (l_i, l_j)
        mat = np.zeros(d)

        for sidx in range(l_i):
            for jidx in range(l_j):
                ns = ls_i.serviceIncreaseOne(
                    ls_i.stateSpace[sidx], ls_j.stateSpace[jidx]
                )
                if ns != -1:
                    mat[sidx, jidx] = (
                        self.queue.arrivalExitRates[ls_i.stateSpace[sidx][1], 0]
                        * self.queue.arrivalInitDistribution[
                            0, ls_j.stateSpace[jidx][1]
                        ]
                        * self.queue.serviceInitDistribution[0, ns]
                    )
        return mat

    def createBackwardInhomMatrix(self, i: int, j: int) -> np.array:
        """
        Returns the matrix of backward transitions from level i to level j in the
        inhomogeneous part of the state space. Assumes i>j.

        Args:
            i (int): The level transitions start from.
            j (int): The level transitions end in.

        Returns:
            np.array: The backward transition rates (matrix).
        """

        ls_i = LocalStateSpace(self.queue)
        ls_j = LocalStateSpace(self.queue)
        ls_i.generateStateSpace(i)
        ls_j.generateStateSpace(j)

        l_i = len(ls_i.stateSpace)
        l_j = len(ls_j.stateSpace)
        d = (l_i, l_j)
        mat = np.zeros(d)

        for sidx in range(l_i):
            for jidx in range(l_j):
                ns = ls_i.serviceReduceOne(ls_i.stateSpace[sidx], ls_j.stateSpace[jidx])
                if ns != -1:
                    sp = ls_i.stateSpace[sidx][0]
                    mat[sidx, jidx] = self.queue.serviceExitRates[ns, 0] * sp[ns]
        return mat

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

        ls_i = LocalStateSpace(self.queue)
        ls_i.generateStateSpace(i)

        l = len(ls_i.stateSpace)
        d = (l, l)
        mat = np.zeros(d)

        # off-diagonal changes
        for sidx in range(l):
            for jidx in range(l):
                if sidx != jidx:
                    if np.array_equal(
                        ls_i.stateSpace[sidx][0], ls_i.stateSpace[jidx][0]
                    ):  # arrival change
                        aj = ls_i.arrivalJumpOne(
                            ls_i.stateSpace[sidx], ls_i.stateSpace[jidx]
                        )
                        mat[sidx, jidx] = self.queue.arrivalGenerator[aj[0], aj[1]]
                    elif (
                        ls_i.stateSpace[sidx][1] == ls_i.stateSpace[jidx][1]
                    ):  # service change
                        sj = ls_i.serviceJumpOne(
                            ls_i.stateSpace[sidx], ls_i.stateSpace[jidx]
                        )
                        if sj[0] != -1 and sj[1] != -1:  # feasible jump
                            sp = ls_i.stateSpace[sidx][0]
                            mat[sidx, jidx] = (
                                sp[sj[0]] * self.queue.serviceGenerator[sj[0], sj[1]]
                            )
        # diagonal changes
        sm = (
            np.sum(mat, axis=1)
            + np.sum(forwardInhomMat, axis=1)
            + np.sum(backwardInhomMat, axis=1)
        )
        for sidx in range(l):
            mat[sidx, sidx] = -sm[sidx]
        return mat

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

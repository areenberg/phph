import math
import numpy as np
import phasedist as ph
from scipy.stats import poisson
from phph.Queue import Queue
from phph.LocalStateSpace import LocalStateSpace
from phph.SubMatrices import SubMatrices
from phph.BlockUniformization import BlockUniformization


class model:
    """
    PH/PH/c queue model. Solves the queue as a quasi-birth-death (QBD) process and
    evaluates its performance metrics, as observed by arriving customers
    ("actual") or by Poisson arrivals, i.e. in continuous time ("virtual").
    """

    def __init__(
        self,
        arrivalInitDistribution: np.array,
        arrivalGenerator: np.array,
        serviceInitDistribution: np.array,
        serviceGenerator: np.array,
        servers: int,
        eps: float = 1e-9,
        neutsMethod: str = "logred",
        boundaryMethod: str = "rk",
    ) -> None:
        """
        Initializes the model and solves the QBD process.

        Args:
            arrivalInitDistribution (np.array): Initial distribution of the
                inter-arrival time distribution (row vector). A list or NumPy
                array/matrix.
            arrivalGenerator (np.array): Phase-type generator of the inter-arrival
                time distribution (matrix). A list of lists or NumPy array/matrix.
            serviceInitDistribution (np.array): Initial distribution of the service
                time distribution (row vector). A list or NumPy array/matrix.
            serviceGenerator (np.array): Phase-type generator of the service time
                distribution (matrix). A list of lists or NumPy array/matrix.
            servers (int): The number of servers.
            eps (float, default=1e-9): The tolerance of the numerical algorithms.
            neutsMethod (str, default="logred"): The algorithm deriving Neuts'
                matrix R, "logred" (logarithmic reduction) or "stewart" (successive
                substitution).
            boundaryMethod (str, default="rk"): The algorithm deriving the boundary
                probabilities, "rk" (the level-dependent matrices R_k) or "gauss"
                (Gaussian elimination of the generator of the boundary levels).

        Notes
        -----
        If the parameters are infeasible, or the queue is unstable, an error is
        printed and every metric returns NaN.
        """

        self.feasibleParam = True
        self.eps = eps
        self.neutsMethod = neutsMethod
        self.boundaryMethod = boundaryMethod
        arrivalInitDistribution = self.__fixVector(arrivalInitDistribution)
        serviceInitDistribution = self.__fixVector(serviceInitDistribution)
        arrivalGenerator = self.__fixMatrix(arrivalGenerator)
        serviceGenerator = self.__fixMatrix(serviceGenerator)
        servers = self.__fixScalar(servers)

        if (
            np.any(np.isnan(servers))
            or not self.feasibleParameters(arrivalInitDistribution, arrivalGenerator)
            or not self.feasibleParameters(serviceInitDistribution, serviceGenerator)
        ):
            self.feasibleParam = False

        if neutsMethod not in ("logred", "stewart"):
            print("Error: neutsMethod must be 'logred' or 'stewart'.")
            self.feasibleParam = False
        if boundaryMethod not in ("rk", "gauss"):
            print("Error: boundaryMethod must be 'rk' or 'gauss'.")
            self.feasibleParam = False

        if self.feasibleParam:
            self.queue = Queue(
                arrivalInitDistribution,
                arrivalGenerator,
                serviceInitDistribution,
                serviceGenerator,
                servers,
            )
            if self.queue.feasible:
                self.initialize()
            else:
                self.feasibleParam = False

    def initialize(self) -> None:
        """
        Generates the sub-matrices, solves the boundary probabilities and precomputes
        the arrival-phase probabilities.

        Returns:
            None
        """

        # create matrices
        self.ls = LocalStateSpace(self.queue)
        self.ls.generateStateSpace(self.queue.servers)
        self.subMats = SubMatrices(self.queue)
        self.subMats.createForwardMatrix(self.ls)
        self.subMats.createBackwardMatrix(self.ls)
        self.subMats.createLocalMatrix(self.ls)
        # derive Neuts' matrix of the homogeneous part
        self.subMats.createNeutsMatrix(self.eps, method=self.neutsMethod)
        if not self.subMats.neutsConverged:
            self.feasibleParam = False
            return
        # solve the boundary probabilities
        if self.boundaryMethod == "rk":
            self.__solveBoundaryRk()
        elif self.boundaryMethod == "gauss":
            self.__solveBoundary(method="gauss")
        # precalculations
        self.__storeAllExitPhase()
        self.__storeAllProbPhasei()
        # waiting time distributions, derived when first needed
        self.waitPH = None
        self.uniformizationTerms = {}

    def meanQueueLength(self) -> float:
        """
        Returns the mean number of customers waiting in the queue.

        Returns:
            float: The mean queue length, or NaN if the model is infeasible.
        """
        if self.feasibleParam:
            l = len(self.ls.stateSpace)
            meanQueue = np.sum(
                np.matmul(
                    self.localStateDist(self.queue.servers + 1),
                    np.linalg.matrix_power(
                        np.subtract(np.identity(l), self.subMats.neutsMat), -2
                    ),
                )
            )
            return meanQueue
        else:
            return float("nan")

    def meanWaitingTime(self) -> float:
        """
        Returns the mean waiting time of the customers.

        Returns:
            float: The mean waiting time, or NaN if the model is infeasible.
        """
        if self.feasibleParam:
            meanWait = self.meanQueueLength() * self.queue.meanInterArrivalTime()
            return meanWait
        else:
            return float("nan")

    def meanOccupancy(self) -> float:
        """
        Returns the mean number of customers in the system.

        Returns:
            float: The mean occupancy, or NaN if the model is infeasible.
        """
        if self.feasibleParam:
            meanOcc = self.meanQueueLength() + (
                self.queue.meanInterServiceTime() / self.queue.meanInterArrivalTime()
            )
            return meanOcc
        else:
            return float("nan")

    def meanResponse(self) -> float:
        """
        Returns the mean response time, i.e. the mean time a customer spends in the
        system.

        Returns:
            float: The mean response time, or NaN if the model is infeasible.
        """
        if self.feasibleParam:
            resp = self.meanOccupancy() * self.queue.meanInterArrivalTime()
            return resp
        else:
            return float("nan")

    def probWait(self, type: str = "actual") -> float:
        """
        Returns the probability of waiting.

        Args:
            type (str, default="actual"): "actual" for the probability observed by
                arriving customers, or "virtual" for that observed by Poisson
                arrivals.

        Returns:
            float: The probability of waiting, or NaN if the model is infeasible.
        """
        if self.feasibleParam:
            if type == "actual":  # observed by the customers
                p = 0
                for k in range(self.queue.servers):
                    p += self.__probKArrivals(k)
                pw = p.item()
                return 1 - pw
            elif type == "virtual":  # observed by Poisson arrivals
                l = len(self.ls.stateSpace)
                return 1 - np.sum(
                    self.boundaryProb[0, 0 : (self.boundaryProb.shape[1] - l)]
                )
        else:
            return float("nan")

    def probEmpty(self, type: str = "actual") -> float:
        """
        Returns the probability that the system is empty.

        Args:
            type (str, default="actual"): "actual" for the probability observed by
                arriving customers, or "virtual" for that observed by Poisson
                arrivals.

        Returns:
            float: The probability that the system is empty, or NaN if the model is
                infeasible.
        """
        if self.feasibleParam:
            if type == "actual":  # observed by the customers
                p = self.__probKArrivals(0)
                return p.item()
            elif type == "virtual":  # observed by Poisson arrivals
                s = self.localState(0)
                return np.sum(self.boundaryProb[0, 0 : len(s)])
        else:
            return float("nan")

    def waitDist(
        self, t: float, type: str = "actual", method: str = "asmussen"
    ) -> float:
        """
        Returns the probability of waiting longer than t units of time, P(W>t).

        Args:
            t (float): The time.
            type (str, default="actual"): "actual" for the waiting time of arriving
                customers, or "virtual" for that of Poisson arrivals.
            method (str, default="asmussen"): The algorithm. "asmussen" evaluates the
                phase-type distribution of the waiting time, which is derived the
                first time it is needed and then reused. The parameters can then be
                returned with waitDistParameters.
                "ramaswami" evaluates the waiting time by uniformization, with the
                coefficients of the series derived the first time they are needed
                and then reused. "brute" builds the QBD observed by the waiting
                customers and adds levels until the probability left out is below
                a tenth of eps; it is kept mainly for research purposes.

        Returns:
            float: The probability of waiting longer than t, or NaN if the model is
                infeasible.
        """
        if self.feasibleParam:
            if method == "asmussen" and type in ("actual", "virtual"):
                return 1 - self.__waitDistPH(type).getcumprob(t)
            elif method == "ramaswami" and type in ("actual", "virtual"):
                return self.__ramaswamiWaitDist(t, type)
            elif method == "brute":
                if type == "actual":
                    return self.__actualWaitDist(t)
                elif type == "virtual":
                    return self.__virtualWaitDist(t)
        else:
            return float("nan")

    def waitDistParameters(self, type: str = "actual") -> tuple:
        """
        Returns the parameters of the phase-type distribution of the waiting time,
        derived with Asmussen's method. The parameters are derived, for both types,
        the first time waitDist is called with method="asmussen", so call waitDist
        first. The waiting time is zero with probability one minus the sum of the
        initial distribution, i.e. the initial distribution sums to the probability
        of waiting.

        Args:
            type (str, default="actual"): "actual" for the waiting time of arriving
                customers, or "virtual" for that of Poisson arrivals.

        Returns:
            tuple: The initial distribution (np.array) and the phase-type generator
                (np.array). None, with a printed warning, if the parameters have not
                been derived yet, or NaN if the model is infeasible.
        """
        if self.feasibleParam:
            if self.waitPH is None:
                print(
                    "Warning: The parameters of the waiting time distribution have not been derived yet. Call waitDist with method='asmussen' first."
                )
                return None
            if type in ("actual", "virtual"):
                waitPH = self.waitPH[type]
                return waitPH.getinitdist(), waitPH.getphasegen()
        else:
            return float("nan")

    def probK(self, k: int, type: str = "actual") -> float:
        """
        Returns the probability of observing k customers in the system.

        Args:
            k (int): The number of customers.
            type (str, default="actual"): "actual" for the probability observed by
                arriving customers, or "virtual" for that observed by Poisson
                arrivals.

        Returns:
            float: The probability of k customers, or NaN if the model is
                infeasible.
        """
        if self.feasibleParam:
            if type == "actual":  # observed by the customers
                return self.__probKArrivals(k).item()
            elif type == "virtual":  # observed by Poisson arrivals
                return np.sum(self.localStateDist(k))
        else:
            return float("nan")

    def __probKArrivals(self, k: int) -> float:
        """
        Returns the probability that an arriving customer finds k customers in the
        system.

        Args:
            k (int): The number of customers.

        Returns:
            float: The probability of finding k customers.
        """
        pr = 0
        for i in range(self.queue.nPhasesArrival()):
            pr += self.__probKPhase(k, i) * self.allExitPhase[0, i]
        return pr

    def __probServiceStateArrivals(self, k: int, j: int) -> float:
        """
        Returns the probability that an arriving customer finds k customers in the
        system and the servers in service state j.

        Args:
            k (int): The number of customers.
            j (int): The service state.

        Returns:
            float: The probability of finding level k and service state j.
        """
        pr = 0
        for i in range(self.queue.nPhasesArrival()):
            pr += self.__probServiceStatePhase(k, i, j) * self.allExitPhase[0, i]
        return pr

    def __probKPhase(self, k: int, i: int) -> float:
        """
        Returns the probability that the process is in level k, given that the arrival
        process is in phase i.

        Args:
            k (int): The level.
            i (int): The arrival phase.

        Returns:
            float: The conditional probability of level k.
        """
        # returns the conditional probability that
        # the process is in level k when the process
        # is also in phase i of the arrival process
        s = self.localState(k)
        ids = [m for m, sublist in enumerate(s) if sublist[1] == i]
        lk = np.zeros((len(s), 1))
        for idx in ids:
            lk[idx] = 1
        numer = np.matmul(self.localStateDist(k), lk)
        return numer / self.__probPhase(i)

    def __probServiceStatePhase(self, k: int, i: int, j: int) -> float:
        """
        Returns the probability that the process is in level k and service state j,
        given that the arrival process is in phase i.

        Args:
            k (int): The level.
            i (int): The arrival phase.
            j (int): The service state.

        Returns:
            float: The conditional probability of level k and service state j.
        """
        # returns the conditional probability that
        # the process is in level k and service in
        # local 'service-state' j when the process
        # is also in phase i of the arrival process
        s = self.localState(k)
        ids = [m for m, sublist in enumerate(s) if sublist[1] == i]
        ids_j = ids[j]
        lk = np.zeros((len(s), 1))
        lk[ids_j] = 1
        numer = np.matmul(self.localStateDist(k), lk)
        return numer / self.allProbPhasei[0, i]

    def __vectorProbServiceStatePhase(
        self,
        i: int,
        nSerStates: int,
        state: list,
        locStateDist: np.array,
    ) -> np.array:
        """
        Returns the probability of each service state of a level, given that the
        arrival process is in phase i.

        Args:
            i (int): The arrival phase.
            nSerStates (int): The number of service states.
            state (list): The local state space of the level.
            locStateDist (np.array): The local state distribution of the level (row
                vector).

        Returns:
            np.array: The conditional probability of each service state (row
                vector).
        """
        # returns a vector of conditional probabilities
        # for each local 'service-state' evaluating if the
        # process is in level k when the process is also in
        # phase i of the arrival process
        prvec = np.zeros((1, nSerStates))
        ids = [m for m, sublist in enumerate(state) if sublist[1] == i]
        for j in range(nSerStates):
            lk = np.zeros((len(state), 1))
            lk[ids[j], 0] = 1
            numer = np.matmul(locStateDist, lk)
            prvec[0, j] = numer.item() / self.allProbPhasei[0, i]
        return prvec

    def __nServiceStates(self, k: int) -> int:
        """
        Returns the number of service states in level k.

        Args:
            k (int): The level.

        Returns:
            int: The number of service states.
        """
        s = self.localState(k)
        ids = [m for m, sublist in enumerate(s) if sublist[1] == 0]
        return len(ids)

    def __probPhase(self, i: int) -> float:
        """
        Returns the probability that the arrival process is in phase i.

        Args:
            i (int): The arrival phase.

        Returns:
            float: The probability of arrival phase i.
        """

        # calculate inhomogeneous part of state space
        beta = 0
        for j in range(self.queue.servers):
            s = self.localState(j)
            ids = [m for m, sublist in enumerate(s) if sublist[1] == i]
            lk = np.zeros((len(s), 1))
            for idx in ids:
                lk[idx] = 1
            beta += np.matmul(self.localStateDist(j), lk)

        # add to the inhomogeneous part
        s = self.localState(self.queue.servers)
        ids = [m for m, sublist in enumerate(s) if sublist[1] == i]
        lk = np.zeros((len(s), 1))
        for idx in ids:
            lk[idx] = 1
        pk = beta + np.matmul(
            np.matmul(
                self.localStateDist(self.queue.servers),
                np.linalg.inv(
                    np.subtract(
                        np.identity(self.subMats.neutsMat.shape[1]),
                        self.subMats.neutsMat,
                    )
                ),
            ),
            lk,
        )
        return pk.item()

    def __probPhaseExit(self, i: int) -> float:
        """
        Returns the probability that the arrival process exits (i.e. an arrival
        occurs) at the next jump out of phase i.

        Args:
            i (int): The arrival phase.

        Returns:
            float: The exit probability.
        """
        # the exit vector of the embedded Markov chain
        exitProb = self.queue.arrivalDist.getembeddedchain()[2]
        return exitProb[i]

    def __storeAllExitPhase(self) -> None:
        """
        Computes the distribution of the phase from which an inter-arrival time ends,
        i.e. the probability that an arrival occurs from each arrival phase, and
        stores it in the attribute allExitPhase (row vector).

        Returns:
            None
        """

        # the expected time spent in each phase times its exit rate, in closed form
        self.allExitPhase = np.reshape(self.queue.arrivalDist.getexitprob(), (1, -1))

    def __storeAllProbPhasei(self) -> None:
        """
        Computes the probability of each arrival phase and stores it in the attribute
        allProbPhasei.

        Returns:
            None
        """
        self.allProbPhasei = np.zeros((1, self.queue.nPhasesArrival()))
        for i in range(self.queue.nPhasesArrival()):
            self.allProbPhasei[0, i] = self.__probPhase(i)

    def localStateDist(self, k: int) -> np.array:
        """
        Returns the local state distribution of level k, i.e. the probability of each
        state in the level.

        Args:
            k (int): The level, i.e. the number of customers in the system.

        Returns:
            np.array: The local state distribution (row vector).
        """

        if k >= self.queue.servers:
            l = len(self.ls.stateSpace)
            xc = self.boundaryProb[
                0, (self.boundaryProb.shape[1] - l) : self.boundaryProb.shape[1]
            ]
            xk = np.matmul(
                xc,
                np.linalg.matrix_power(self.subMats.neutsMat, (k - self.queue.servers)),
            )
        elif k > 0:
            ls = LocalStateSpace(self.queue)
            a = 0
            for i in range(k + 1):
                ls.generateStateSpace(i)
                a += len(ls.stateSpace)
            ls.generateStateSpace(k)
            b = len(ls.stateSpace)
            xk = self.boundaryProb[0, (a - b) : a]
        elif k == 0:
            ls = LocalStateSpace(self.queue)
            ls.generateStateSpace(0)
            l = len(ls.stateSpace)
            xk = self.boundaryProb[0, 0:l]
        else:
            print("Error: Level i cannot be a negative number.")
        return xk

    def localState(self, k: int) -> list:
        """
        Returns the local state space of level k. Each state is a list [s, i], where
        s holds the number of busy servers in each service phase and i is the
        arrival phase.

        Args:
            k (int): The level, i.e. the number of customers in the system.

        Returns:
            list: The states of the level.
        """

        ls = LocalStateSpace(self.queue)
        ls.generateStateSpace(k)
        return ls.stateSpace

    def __solveBoundaryRk(self) -> None:
        """
        Solves the boundary probabilities with the level-dependent matrices R_k and
        stores them, normalized, in the attribute boundaryProb. The levels from zero
        to the number of servers, c, are solved by the backward recursion

            R_k = -F_k (L_{k+1} + R_{k+1} B_{k+2})^-1,   k = c-1, ..., 0,

        where F_k, L_k and B_k are the forward, local and backward matrices of
        level k, and the recursion starts from the corner matrix at level c (the
        local matrix of level c with the levels above folded in through Neuts'
        matrix R). Then x_{k+1} = x_k R_k. Using this method, neither the generator
        of the boundary part nor Gaussian elimination is needed. Assumes Neuts'
        matrix has been derived.

        Returns:
            None

        References:
            Baumann, H., & Sandmann, W. (2010). Numerical solution of level
            dependent quasi-birth-and-death processes. Procedia Computer Science,
            1(1), 1561-1569.
        """

        c = self.queue.servers

        # forward, backward and local matrices of the inhomogeneous part
        forwardMats = []
        backwardMats = [None]
        localMats = [np.asarray(self.queue.arrivalGenerator, dtype=float)]
        for k in range(c):
            forwardMats.append(self.subMats.createForwardInhomMatrix(k, k + 1))
            backwardMats.append(self.subMats.createBackwardInhomMatrix(k + 1, k))
        for k in range(1, c):
            localMats.append(
                self.subMats.createLocalInhomMatrix(
                    k, forwardMats[k], backwardMats[k]
                )
            )

        # backward recursion for R_k, starting from the corner matrix at level c
        uMat = self.subMats.createCornerMatrix()
        rMats = [None] * c
        for k in reversed(range(c)):
            # R_k = -F_k U_{k+1}^-1
            rMats[k] = -np.transpose(
                np.linalg.solve(np.transpose(uMat), np.transpose(forwardMats[k]))
            )
            # U_k = L_k + R_k B_{k+1}
            uMat = localMats[k] + np.matmul(rMats[k], backwardMats[k + 1])

        # solve x_0 U_0 = 0 with one equation replaced by x_0 e = 1
        A = np.transpose(uMat).copy()
        A[-1, :] = 1
        b = np.zeros(A.shape[0])
        b[-1] = 1
        x = [np.linalg.solve(A, b)]

        # the remaining boundary levels, x_{k+1} = x_k R_k
        for k in range(c):
            x.append(np.matmul(x[k], rMats[k]))

        # normalize, folding in the levels above c through (I-R)^-1
        l = self.subMats.neutsMat.shape[0]
        scaler = sum(np.sum(xk) for xk in x[:c]) + np.matmul(
            x[c],
            np.linalg.solve(
                np.subtract(np.identity(l), self.subMats.neutsMat), np.ones(l)
            ),
        )
        self.boundaryProb = np.concatenate(x)[np.newaxis, :] / scaler

    def __solveBoundary(self, method: str = "gauss") -> None:
        """
        Solves the boundary probabilities from the generator of the boundary levels
        and stores them, normalized, in the attribute boundaryProb. Assumes Neuts'
        matrix has been derived.

        Args:
            method (str, default="gauss"): The solution method, "gauss" (Gaussian
                elimination) or "power" (the power method).

        Returns:
            None
        """

        boundaryMat = self.__createBoundaryMatrix()

        if method == "gauss":
            # solve using gaussian elimination
            x = self.__gaussianElim(boundaryMat)
        elif method == "power":
            # solve using the power method
            x = self.__powerMethod(boundaryMat)
        x = np.transpose(x)

        # normalize
        scaler = np.sum(x[0, 0 : x.shape[1] - self.subMats.localMat.shape[0]]) + np.sum(
            np.matmul(
                x[0, x.shape[1] - self.subMats.localMat.shape[0] : x.shape[1]],
                np.linalg.inv(
                    np.subtract(
                        np.identity(self.subMats.neutsMat.shape[1]),
                        self.subMats.neutsMat,
                    )
                ),
            )
        )
        self.boundaryProb = (1 / scaler) * x

    def __createBoundaryMatrix(self) -> np.array:
        """
        Returns the generator of the boundary part of the QBD process, i.e. the
        levels from zero to the number of servers, with the levels above folded in
        through Neuts' matrix. Assumes Neuts' matrix has been derived.

        Returns:
            np.array: The boundary generator (matrix).
        """

        templs = LocalStateSpace(self.queue)
        dim = 0
        for i in range(self.queue.servers + 1):
            templs.generateStateSpace(i)
            dim += len(templs.stateSpace)
        boundMat = np.zeros((dim, dim))

        dim_i = 0
        dim_j = 0
        for i in range(self.queue.servers + 1):
            if i == 0:
                fMat = self.subMats.createForwardInhomMatrix(i, i + 1)
                lMat = self.queue.arrivalGenerator
                boundMat[0 : lMat.shape[0], 0 : lMat.shape[1]] = lMat
                boundMat[
                    0 : fMat.shape[0], lMat.shape[1] : (lMat.shape[1] + fMat.shape[1])
                ] = fMat
                dim_i += fMat.shape[0]
            elif i == self.queue.servers:
                bMat = self.subMats.createBackwardInhomMatrix(i, i - 1)
                lMat = self.subMats.createCornerMatrix()
                boundMat[
                    dim_i : (dim_i + bMat.shape[0]), dim_j : (dim_j + bMat.shape[1])
                ] = bMat
                boundMat[
                    dim_i : (dim_i + lMat.shape[0]),
                    (dim_j + bMat.shape[1]) : (dim_j + bMat.shape[1] + lMat.shape[1]),
                ] = lMat
            else:
                fMat = self.subMats.createForwardInhomMatrix(i, i + 1)
                bMat = self.subMats.createBackwardInhomMatrix(i, i - 1)
                lMat = self.subMats.createLocalInhomMatrix(i, fMat, bMat)

                boundMat[
                    dim_i : (dim_i + bMat.shape[0]), dim_j : (dim_j + bMat.shape[1])
                ] = bMat
                boundMat[
                    dim_i : (dim_i + lMat.shape[0]),
                    (dim_j + bMat.shape[1]) : (dim_j + bMat.shape[1] + lMat.shape[1]),
                ] = lMat
                boundMat[
                    dim_i : (dim_i + fMat.shape[0]),
                    (dim_j + bMat.shape[1] + lMat.shape[1]) : (
                        dim_j + bMat.shape[1] + lMat.shape[1] + fMat.shape[1]
                    ),
                ] = fMat

                dim_i += bMat.shape[0]
                dim_j += bMat.shape[1]

        return boundMat

    def __powerMethod(self, Q: np.array) -> np.array:
        """
        Returns the stationary distribution of a generator, computed by the power
        method.

        Args:
            Q (np.array): The generator (matrix).

        Returns:
            np.array: The stationary distribution (column vector).
        """

        # create the P matrix
        qdiag = np.diag(Q)
        offset = 1e-3
        deltat = 1 / (np.max(np.abs(qdiag)) + offset)
        P = Q * deltat + np.identity(Q.shape[0])
        Pt = np.transpose(P)

        # initialize with random solution
        pi = np.random.rand(Q.shape[0], 1)
        sm = np.sum(pi, axis=0)
        pi_new = pi / sm

        diff = 1
        while diff > self.eps:
            pi_old = np.copy(pi_new)
            # update
            pi_new = np.matmul(Pt, pi_old)
            # normalize
            sm = np.sum(pi_new, axis=0)
            pi_new = pi_new / sm
            # evaluate convergence
            diff = np.max(np.abs(pi_new - pi_old) / pi_new)

        return pi_new

    def __gaussianElim(self, Q: np.array) -> np.array:
        """
        Returns the stationary distribution of a generator, computed by Gaussian
        elimination.

        Args:
            Q (np.array): The generator (matrix).

        Returns:
            np.array: The stationary distribution (column vector).
        """

        A = np.transpose(Q)

        # reduction
        for i in range(A.shape[0] - 1):
            for j in range(i + 1, A.shape[0]):
                mult = -A[j, i] / A[i, i]
                A[j, i] = 0
                for k in range(i + 1, A.shape[1]):
                    A[j, k] += mult * A[i, k]

        # backsubstitution
        pi = np.zeros((A.shape[0], 1))
        pi[-1, 0] = 1
        for i in range(A.shape[0] - 2, -1, -1):
            sm = 0
            for j in range(i + 1, A.shape[0]):
                sm += A[i, j] * pi[j, 0]
            pi[i] = -sm / A[i, i]

        # normalization
        sm = np.sum(pi, axis=0)
        pi = pi / sm

        return pi

    def __actualWaitDist(self, t: float) -> float:
        """
        Returns the probability that an arriving customer waits longer than t units
        of time.

        Args:
            t (float): The time.

        Returns:
            float: The probability of waiting longer than t.
        """

        # fundamental parameters
        l = len(self.ls.stateSpace)
        state = self.localState(self.queue.servers)
        xc = self.boundaryProb[
            0, (self.boundaryProb.shape[1] - l) : self.boundaryProb.shape[1]
        ]
        pw = self.probWait(type="actual")

        # construct QBD observed by arriving customers that have to wait
        gamma_s = np.matrix([[1.0]])
        T_s = np.matrix([[-1]])
        queue_s = Queue(
            gamma_s,
            T_s,
            self.queue.serviceInitDistribution,
            self.queue.serviceGenerator,
            self.queue.servers,
            checkStability=False,
        )
        subMats_s = SubMatrices(queue_s)
        ls = LocalStateSpace(queue_s)
        ls.generateStateSpace(queue_s.servers)
        subMats_s.createForwardMatrix(ls)
        subMats_s.createBackwardMatrix(ls)
        subMats_s.createLocalMatrix(ls)
        lMat = subMats_s.localMat + np.diag(np.sum(subMats_s.forwardMat, axis=1))
        bMat = subMats_s.backwardMat
        nSerStates = lMat.shape[0]

        # compute initial distribution, adding levels until the probability left
        # out is below a tenth of eps
        cm = 0
        ct = self.queue.servers - 1
        while (pw - cm) > 0.1 * self.eps:
            ct += 1
            locStateDist = np.matmul(
                xc,
                np.linalg.matrix_power(
                    self.subMats.neutsMat, (ct - self.queue.servers)
                ),
            )

            pr = np.zeros((1, nSerStates))
            for i in range(self.queue.nPhasesArrival()):
                prvec = self.__vectorProbServiceStatePhase(
                    i, nSerStates, state, locStateDist
                )
                for j in range(nSerStates):
                    pr[0, j] += prvec[0, j] * self.allExitPhase[0, i]
            cm += np.sum(pr)

        y = np.zeros((1, (ct - self.queue.servers + 1) * nSerStates))
        z = 0
        for k in range(self.queue.servers, ct + 1):
            locStateDist = np.matmul(
                xc,
                np.linalg.matrix_power(self.subMats.neutsMat, (k - self.queue.servers)),
            )
            pr = np.zeros((1, nSerStates))
            for i in range(self.queue.nPhasesArrival()):
                prvec = self.__vectorProbServiceStatePhase(
                    i, nSerStates, state, locStateDist
                )
                for j in range(nSerStates):
                    pr[0, j] += prvec[0, j] * self.allExitPhase[0, i]
            y[0, z : z + nSerStates] = pr
            z += nSerStates

        # employ uniformization
        uni = BlockUniformization(bMat, lMat)
        return uni.run(y, t)

    def __virtualWaitDist(self, t: float) -> float:
        """
        Returns the probability that a Poisson arrival waits longer than t units of
        time.

        Args:
            t (float): The time.

        Returns:
            float: The probability of waiting longer than t.
        """

        # fundamental parameters
        l = len(self.ls.stateSpace)
        state = self.localState(self.queue.servers)
        xc = self.boundaryProb[
            0, (self.boundaryProb.shape[1] - l) : self.boundaryProb.shape[1]
        ]
        pw = self.probWait(type="virtual")

        # construct QBD observed by arriving customers that have to wait
        gamma_s = np.matrix([[1.0]])
        T_s = np.matrix([[-1]])
        queue_s = Queue(
            gamma_s,
            T_s,
            self.queue.serviceInitDistribution,
            self.queue.serviceGenerator,
            self.queue.servers,
            checkStability=False,
        )
        subMats_s = SubMatrices(queue_s)
        ls = LocalStateSpace(queue_s)
        ls.generateStateSpace(queue_s.servers)
        subMats_s.createForwardMatrix(ls)
        subMats_s.createBackwardMatrix(ls)
        subMats_s.createLocalMatrix(ls)
        lMat = subMats_s.localMat + np.diag(np.sum(subMats_s.forwardMat, axis=1))
        bMat = subMats_s.backwardMat
        nSerStates = lMat.shape[0]

        # compute initial distribution, adding levels until the probability left
        # out is below a tenth of eps
        cm = 0
        ct = self.queue.servers - 1
        while (pw - cm) > 0.1 * self.eps:
            ct += 1
            locStateDist = np.matmul(
                xc,
                np.linalg.matrix_power(
                    self.subMats.neutsMat, (ct - self.queue.servers)
                ),
            )

            pr = np.zeros((1, nSerStates))
            for i in range(self.queue.nPhasesArrival()):
                ids = [m for m, sublist in enumerate(state) if sublist[1] == i]
                for j in range(nSerStates):
                    lk = np.zeros((len(state), 1))
                    lk[ids[j], 0] = 1
                    pr[0, j] += np.matmul(locStateDist, lk).item()
            cm += np.sum(pr)

        y = np.zeros((1, (ct - self.queue.servers + 1) * nSerStates))
        z = 0
        for k in range(self.queue.servers, ct + 1):
            locStateDist = np.matmul(
                xc,
                np.linalg.matrix_power(self.subMats.neutsMat, (k - self.queue.servers)),
            )
            pr = np.zeros((1, nSerStates))
            for i in range(self.queue.nPhasesArrival()):
                ids = [m for m, sublist in enumerate(state) if sublist[1] == i]
                for j in range(nSerStates):
                    lk = np.zeros((len(state), 1))
                    lk[ids[j], 0] = 1
                    pr[0, j] += np.matmul(locStateDist, lk).item()
            y[0, z : z + nSerStates] = pr
            z += nSerStates

        # employ uniformization
        uni = BlockUniformization(bMat, lMat)
        return uni.run(y, t)

    def __allBusyMatrices(self) -> tuple:
        """
        Returns the matrices of the service process while all servers are busy, as
        a function of the service state (the number of busy servers in each service
        phase) alone. The first holds the phase changes, with all outflow on the
        diagonal (including service completions). The second holds the completions
        followed by the next customer in the queue starting service. Their sum is a
        generator.

        Returns:
            tuple: The phase-change matrix (np.array) and the completion matrix
                (np.array).
        """

        # the homogeneous blocks are A1 = T (x) I + I (x) Sc and A2 = I (x) Ac, with
        # the arrival phase as the outer index
        nSerStates = self.ls.serviceSpaceSize(self.queue.servers)
        Sc = self.subMats.localMat[
            0:nSerStates, 0:nSerStates
        ] - self.queue.arrivalGenerator[0, 0] * np.identity(nSerStates)
        Ac = self.subMats.backwardMat[0:nSerStates, 0:nSerStates]
        return Sc, Ac

    def __levelSumDist(self) -> np.array:
        """
        Returns the sum of the local state distributions of the levels from the
        number of servers and up, i.e. x_c (I-R)^-1.

        Returns:
            np.array: The summed distribution (row vector).
        """

        l = len(self.ls.stateSpace)
        xc = self.boundaryProb[
            0, (self.boundaryProb.shape[1] - l) : self.boundaryProb.shape[1]
        ]
        return np.transpose(
            np.linalg.solve(
                np.transpose(np.subtract(np.identity(l), self.subMats.neutsMat)),
                np.transpose(xc),
            )
        )

    def __waitDistPH(self, type: str) -> ph.dist:
        """
        Returns the phase-type distribution of the waiting time. The distributions
        of both types are derived with Asmussen's method the first time this method
        is called, and are stored in the attribute waitPH.

        In all-busy time, let a be the distribution of the service state, pB the
        probability that all servers are busy, and T the matrix that solves
        T = Sc + H(T) Ac, where H(T) is the integral of exp(Tu) with respect to the
        inter-arrival time distribution. H(T) is derived from the QBD as
        (alpha (x) I)(-U)^-1 (t (x) I), where U = A1 + R A2. Then the actual waiting
        time is zero with probability 1-pB(a phi)/lambda, where phi = (T-Sc)e, and
        otherwise phase-type with initial distribution r_i = a_i phi_i / (a phi) and
        generator diag(a)^-1 T' diag(a) (time reversal). The virtual waiting time is
        phase-type with initial distribution pB a and generator T. This last result
        is not stated in the references. It follows from the same argument: in
        all-busy time, the virtual waiting time has the same distribution as the
        time in system of the most recent customer to enter service. It agrees with
        the uniformization method to about 1e-11.

        Args:
            type (str): "actual" for the waiting time of arriving customers, or
                "virtual" for that of Poisson arrivals.

        Returns:
            ph.dist: The distribution of the waiting time. Its initial distribution
                sums to the probability of waiting.

        References:
            Asmussen, S., & O'Cinneide, C. A. (1998). Representations for
            matrix-geometric and matrix-exponential steady-state distributions with
            applications to many-server queues. Stochastic Models, 14(1-2),
            369-387.

            Asmussen, S., & Moller, J. R. (2001). Calculation of the steady state
            waiting time distribution in GI/PH/c and MAP/PH/c queues. Queueing
            Systems, 37, 9-29.

            Sengupta, B. (1989). Markov processes whose steady state distribution is
            matrix-exponential with an application to the GI/PH/1 queue. Advances in
            Applied Probability, 21, 159-180.
        """

        if self.waitPH is None:
            Sc, Ac = self.__allBusyMatrices()
            nSerStates = Sc.shape[0]
            identS = np.identity(nSerStates)
            alpha = np.asarray(self.queue.arrivalInitDistribution, dtype=float)
            exitRates = np.asarray(self.queue.arrivalExitRates, dtype=float)

            # Sengupta's matrix T = Sc + H(T) Ac, with H(T) taken from the QBD
            hMat = np.matmul(
                np.kron(alpha, identS),
                np.linalg.solve(
                    -self.subMats.createCornerMatrix(), np.kron(exitRates, identS)
                ),
            )
            T = Sc + np.matmul(hMat, Ac)

            # the service state in all-busy time
            v = np.matmul(
                self.__levelSumDist(),
                np.kron(np.ones((self.queue.nPhasesArrival(), 1)), identS),
            ).ravel()
            pB = np.sum(v)
            a = v / pB

            # the actual waiting time, by time reversal on the service states in use
            phi = np.matmul(T - Sc, np.ones(nSerStates))
            arrivalRate = 1 / self.queue.meanInterArrivalTime()
            pWait = pB * np.dot(a, phi) / arrivalRate
            keep = a > 0
            aKeep = a[keep]
            r = aKeep * phi[keep] / np.dot(aKeep, phi[keep])
            G = np.linalg.solve(
                np.diag(aKeep),
                np.matmul(np.transpose(T[np.ix_(keep, keep)]), np.diag(aKeep)),
            )

            self.waitPH = {
                "actual": ph.dist(initdist=(pWait * r)[np.newaxis, :], phgen=G),
                "virtual": ph.dist(initdist=(pB * a)[np.newaxis, :], phgen=T),
            }
        return self.waitPH[type]

    def __ramaswamiWaitDist(self, t: float, type: str) -> float:
        """
        Returns the probability of waiting longer than t units of time, evaluated by
        uniformization of the service process while all servers are busy:

            P(W>t) = sum_n d_n exp(-theta t) (theta t)^n / n!,

        where d_n = x_c (I-R)^-1 H_n e, H_0 = F, H_{n+1} = H_n P + R H_n P0,
        P = I + Sc/theta and P0 = Ac/theta. F weights the arrival phases by their
        exit rates divided by the arrival rate ("actual") or by one ("virtual").
        The coefficients d_n do not depend on t. They are derived, until d_n is
        below a tenth of eps, the first time this method is called with a given
        type, and are stored in the attribute uniformizationTerms.

        Args:
            t (float): The time.
            type (str): "actual" for the waiting time of arriving customers, or
                "virtual" for that of Poisson arrivals.

        Returns:
            float: The probability of waiting longer than t.

        References:
            Ramaswami, V., & Lucantoni, D. M. (1985). Algorithms for the
            multi-server queue with phase type service. Stochastic Models, 1(3),
            393-417.
        """

        if type not in self.uniformizationTerms:
            Sc, Ac = self.__allBusyMatrices()
            nSerStates = Sc.shape[0]
            identS = np.identity(nSerStates)
            R = self.subMats.neutsMat

            # the uniformized all-busy service process
            theta = np.max(-np.diag(Sc))
            P = identS + Sc / theta
            P0 = Ac / theta

            # weights of the arrival phases
            if type == "actual":
                weights = (
                    np.asarray(self.queue.arrivalExitRates, dtype=float)
                    * self.queue.meanInterArrivalTime()
                )
            elif type == "virtual":
                weights = np.ones((self.queue.nPhasesArrival(), 1))
            H = np.kron(weights, identS)

            left = self.__levelSumDist()
            e = np.ones(nSerStates)
            d = [np.matmul(np.matmul(left, H), e).item()]
            while d[-1] > 0.1 * self.eps:
                H = np.matmul(H, P) + np.matmul(np.matmul(R, H), P0)
                d.append(np.matmul(np.matmul(left, H), e).item())
            self.uniformizationTerms[type] = (theta, np.array(d))

        theta, d = self.uniformizationTerms[type]
        if t == 0:
            return d[0]
        return np.sum(d * poisson.pmf(np.arange(d.size), theta * t))

    def __fixVector(self, vec: np.array) -> np.array:
        """
        Converts an input vector to a NumPy row vector.

        Args:
            vec (np.array): The vector, as a list of floats or a NumPy array/matrix.

        Returns:
            np.array: The row vector, or NaN if the input is infeasible.
        """
        if isinstance(vec, np.ndarray) and vec.ndim == 1:
            return np.matrix(vec)
        elif isinstance(vec, list) and len(vec) >= 1 and isinstance(vec[0], float):
            return np.matrix(np.array(vec))
        elif isinstance(vec, np.matrix) and vec.shape[0] > 1 and vec.shape[1] == 1:
            return vec.T
        elif isinstance(vec, np.matrix) and vec.shape[0] == 1 and vec.shape[1] >= 1:
            return vec
        else:
            print("Error: Infeasible input vector")
            return float("nan")

    def __fixMatrix(self, mat: np.array) -> np.array:
        """
        Converts an input matrix to a NumPy matrix.

        Args:
            mat (np.array): The matrix, as a list of lists or a NumPy array/matrix.

        Returns:
            np.array: The matrix, or NaN if the input is infeasible.
        """
        if isinstance(mat, np.ndarray) and mat.ndim == 2:
            return np.matrix(mat)
        elif (
            isinstance(mat, list)
            and len(mat) >= 1
            and not isinstance(mat[0], int)
            and not isinstance(mat[0], float)
            and len(mat[0]) >= 1
        ):
            return np.matrix(np.array(mat))
        elif isinstance(mat, np.matrix) and mat.shape[0] == mat.shape[1]:
            return mat
        else:
            print("Error: Infeasible input matrix")
            return float("nan")

    def __fixScalar(self, n: int) -> int:
        """
        Checks that an input scalar is a positive integer. A float is converted to
        an integer with a warning.

        Args:
            n (int): The scalar.

        Returns:
            int: The scalar, or NaN if the input is infeasible.
        """
        if isinstance(n, float):
            n = int(n)
            print("Warning: Possibly lossy conversion from 'float' to 'int'.")
        elif not isinstance(n, int):
            print("Error: Infeasible input scalar.")
            return float("nan")
        if n <= 0:
            print("Error: Infeasible input scalar.")
            return float("nan")
        return n

    def feasibleParameters(self, dist: np.array, gen: np.array) -> bool:
        """
        Checks that an initial distribution and a phase-type generator define a
        feasible phase-type distribution.

        Args:
            dist (np.array): The initial distribution (row vector).
            gen (np.array): The phase-type generator (matrix).

        Returns:
            bool: True if feasible; otherwise False.
        """
        if np.any(np.isnan(dist)) or np.any(np.isnan(gen)):
            return False
        if gen.shape[0] != gen.shape[1]:
            print(
                "Error: In the PH generators, the number of rows must equal the number of columns."
            )
            return False
        elif dist.shape[1] != gen.shape[0]:
            print(
                "Error: The number of elements in the initial distribution must equal the number of rows and columns in the corresponding PH generator."
            )
            return False
        exvec = -np.sum(gen, axis=1)
        v = np.asarray(exvec).flatten()
        if np.any(v < 0) or np.sum(exvec) == 0:
            print("Error: Infeasible PH generator.")
            return False
        sm = np.sum(dist)
        if sm > 1 or sm < 0:
            print("Error: Infeasible initial distribution.")
            return False
        return True

import math
import numbers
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
                inter-arrival time distribution. A list or NumPy array/matrix.
            arrivalGenerator (np.array): Phase-type generator of the inter-arrival
                time distribution (matrix). A list of lists or NumPy array/matrix.
            serviceInitDistribution (np.array): Initial distribution of the service
                time distribution. A list or NumPy array/matrix.
            serviceGenerator (np.array): Phase-type generator of the service time
                distribution (matrix). A list of lists or NumPy array/matrix.
            servers (int): The number of servers.
            eps (float, default=1e-9): The tolerance of the numerical algorithms.
            neutsMethod (str, default="logred"): The algorithm deriving Neuts'
                matrix R, "logred" (logarithmic reduction) or "stewart" (successive
                substitution).
            boundaryMethod (str, default="rk"): The algorithm deriving the boundary
                probabilities, "rk" (the level-dependent matrices R_k), "gauss"
                (Gaussian elimination of the generator of the boundary levels) or
                "power" (the power method on the generator of the boundary levels).

        Raises:
            TypeError: If servers or eps is not a number.
            ValueError: If a parameter is infeasible, a method is unknown, or the
                queue is unstable.
            RuntimeError: If Neuts' matrix or the power method does not converge.
        """

        if neutsMethod not in ("logred", "stewart"):
            raise ValueError(
                f"neutsMethod must be 'logred' or 'stewart', not {neutsMethod!r}."
            )
        if boundaryMethod not in ("rk", "gauss", "power"):
            raise ValueError(
                "boundaryMethod must be 'rk', 'gauss' or 'power', not "
                f"{boundaryMethod!r}."
            )
        if isinstance(eps, bool) or not isinstance(eps, numbers.Real):
            raise TypeError(f"eps must be a number, not {eps.__class__.__name__}.")
        if not 0 < eps < math.inf:
            raise ValueError(f"eps must be a positive, finite number, not {eps!r}.")

        self.eps = float(eps)
        self.neutsMethod = neutsMethod
        self.boundaryMethod = boundaryMethod
        arrivalInitDistribution = self.__fixVector(
            arrivalInitDistribution, "arrivalInitDistribution"
        )
        serviceInitDistribution = self.__fixVector(
            serviceInitDistribution, "serviceInitDistribution"
        )
        arrivalGenerator = self.__fixMatrix(arrivalGenerator, "arrivalGenerator")
        serviceGenerator = self.__fixMatrix(serviceGenerator, "serviceGenerator")
        servers = self.__fixScalar(servers, "servers", 1)
        self.__checkPhaseType(arrivalInitDistribution, arrivalGenerator, "arrival")
        self.__checkPhaseType(serviceInitDistribution, serviceGenerator, "service")

        self.queue = Queue(
            arrivalInitDistribution,
            arrivalGenerator,
            serviceInitDistribution,
            serviceGenerator,
            servers,
        )
        self.initialize()

    def initialize(self) -> None:
        """
        Generates the sub-matrices, solves the boundary probabilities and precomputes
        the arrival-phase probabilities.

        Returns:
            None

        Raises:
            RuntimeError: If Neuts' matrix or the power method does not converge.
        """

        # create matrices
        self.ls = LocalStateSpace(self.queue)
        self.ls.generateStateSpace(self.queue.servers)
        self.subMats = SubMatrices(self.queue)
        self.subMats.createForwardMatrix(self.ls)
        self.subMats.createBackwardMatrix()
        self.subMats.createLocalMatrix()
        # derive Neuts' matrix of the homogeneous part
        self.subMats.createNeutsMatrix(self.eps, method=self.neutsMethod)
        # solve the boundary probabilities
        if self.boundaryMethod == "rk":
            self.__solveBoundaryRk()
        else:
            self.__solveBoundary(method=self.boundaryMethod)
        # precalculations
        self.__storeArrivalRate()
        # waiting time distributions, derived when first needed
        self.waitPH = None
        self.uniformizationTerms = {}
        self.decayRate = None

    def meanQueueLength(self, type: str = "actual") -> float:
        """
        Returns the mean number of customers waiting in the queue.

        Args:
            type (str, default="actual"): "actual" for the queue length observed by
                arriving customers, or "virtual" for that observed by Poisson
                arrivals, i.e. the time average.

        Returns:
            float: The mean queue length.

        Raises:
            ValueError: If type is unknown.
        """
        self.__checkType(type)
        # sum_k (k-c) x_k over the levels k > c, i.e. x_{c+1} (I-R)^-2
        l = len(self.ls.stateSpace)
        levelSum = np.matmul(
            self.localStateDist(self.queue.servers + 1),
            np.linalg.matrix_power(
                np.subtract(np.identity(l), self.subMats.neutsMat), -2
            ),
        )
        if type == "actual":  # observed by the customers
            return float(np.sum(self.__exitRateWeighted(levelSum)) / self.arrivalRate)
        else:  # observed by Poisson arrivals
            return np.sum(levelSum)

    def meanWaitingTime(self, type: str = "actual", method: str = "little") -> float:
        """
        Returns the mean waiting time.

        Args:
            type (str, default="actual"): "actual" for the waiting time of arriving
                customers, or "virtual" for that of Poisson arrivals.
            method (str, default="little"): The algorithm. "little" applies Little's
                law to the mean queue length, E[W] = E[Q]/lambda, for type="actual".
                Little's law does not give the virtual waiting time, so for
                type="virtual" "little" uses the phase-type distribution of the
                waiting time, as "asmussen" does. "asmussen" (the phase-type
                distribution of the waiting time) and "ramaswami" (the
                uniformization series) are as in waitMoment.

        Returns:
            float: The mean waiting time.

        Raises:
            ValueError: If type or method is unknown.
            RuntimeError: If the "ramaswami" method does not reach the tolerance.
        """
        self.__checkType(type)
        if method == "little":
            if type == "actual":  # Little's law
                return (
                    self.meanQueueLength(type="virtual")
                    * self.queue.meanInterArrivalTime()
                )
            method = "asmussen"
        elif method not in ("asmussen", "ramaswami"):
            raise ValueError(
                "method must be 'little', 'asmussen' or 'ramaswami', not "
                f"{method!r}."
            )
        return self.waitMoment(1, type=type, method=method)

    def varWaitingTime(self, type: str = "actual", method: str = "asmussen") -> float:
        """
        Returns the variance of the waiting time.

        Args:
            type (str, default="actual"): "actual" for the waiting time of arriving
                customers, or "virtual" for that of Poisson arrivals.
            method (str, default="asmussen"): The algorithm, "asmussen" (the
                phase-type distribution of the waiting time) or "ramaswami" (the
                uniformization series). See waitMoment.

        Returns:
            float: The variance of the waiting time.

        Raises:
            ValueError: If type or method is unknown.
            RuntimeError: If the "ramaswami" method does not reach the tolerance.
        """
        mean = self.waitMoment(1, type=type, method=method)
        return self.waitMoment(2, type=type, method=method) - mean**2

    def waitMoment(
        self, k: int, type: str = "actual", method: str = "asmussen"
    ) -> float:
        """
        Returns the k'th moment of the waiting time, E[W^k]. The atom at zero (no
        waiting) contributes nothing.

        Args:
            k (int): The order of the moment, at least 1.
            type (str, default="actual"): "actual" for the waiting time of arriving
                customers, or "virtual" for that of Poisson arrivals.
            method (str, default="asmussen"): The algorithm. "asmussen" uses the
                phase-type distribution (a, G) of the waiting time (see
                waitDistParameters): E[W^k] = k! a (-G)^-k e. "ramaswami" uses the
                coefficients d_n of the uniformization series of waitDist:
                E[W^k] = k theta^-k sum_n d_n (n+k-1)! / n!, with the series
                extended until the part left out is below a tenth of eps relative
                to the sum.

        Returns:
            float: The k'th moment of the waiting time.

        Raises:
            TypeError: If k is not a number.
            ValueError: If k is not a whole number of at least 1, or type or
                method is unknown.
            RuntimeError: If the "ramaswami" method does not reach the tolerance.

        References:
            Ramaswami, V., & Lucantoni, D. M. (1985). Algorithms for the
            multi-server queue with phase type service. Stochastic Models, 1(3),
            393-417.
        """
        k = self.__fixScalar(k, "k", 1)
        self.__checkType(type)
        self.__checkWaitMethod(method)
        if method == "asmussen":
            initDist, phGen = self.waitDistParameters(type=type)
            # k! (-G)^-k e, one factor at a time
            moment = np.ones(phGen.shape[0])
            for i in range(1, k + 1):
                moment = i * np.linalg.solve(-phGen, moment)
            return float(np.matmul(initDist, moment).item())
        else:
            theta = self.__ramaswamiSeries(type)["theta"]
            return float(k * self.__ramaswamiSum(type, k, 1.0) / theta**k)

    def waitMGF(
        self, s: float, type: str = "actual", method: str = "asmussen"
    ) -> float:
        """
        Returns the moment generating function of the waiting time, E[exp(sW)],
        including the atom at zero. It is finite only for s below the decay rate
        of the waiting time, -max Re(eig(G)), where G is the generator of the
        phase-type distribution of the waiting time. Negative s gives the
        Laplace-Stieltjes transform, E[exp(-uW)] with u = -s.

        Args:
            s (float): The argument, below the decay rate.
            type (str, default="actual"): "actual" for the waiting time of arriving
                customers, or "virtual" for that of Poisson arrivals.
            method (str, default="asmussen"): The algorithm. "asmussen" uses the
                phase-type distribution (a, G) of the waiting time:
                E[exp(sW)] = 1 - a e + a (-sI - G)^-1 (-G e). "ramaswami" uses the
                coefficients d_n of the uniformization series of waitDist:
                E[exp(sW)] = 1 + s / (theta - s) sum_n d_n (theta / (theta - s))^n,
                with the series extended until the part left out is below a tenth
                of eps relative to the sum. The series converges slowly for s
                close to the decay rate.

        Returns:
            float: The moment generating function at s.

        Raises:
            TypeError: If s is not a number.
            ValueError: If s is not finite or not below the decay rate, or type or
                method is unknown.
            RuntimeError: If the "ramaswami" method does not reach the tolerance.

        References:
            Ramaswami, V., & Lucantoni, D. M. (1985). Algorithms for the
            multi-server queue with phase type service. Stochastic Models, 1(3),
            393-417.
        """
        self.__checkType(type)
        self.__checkWaitMethod(method)
        if isinstance(s, bool) or not isinstance(s, numbers.Real):
            raise TypeError(f"s must be a number, not {s.__class__.__name__}.")
        if not -math.inf < s < math.inf:
            raise ValueError(f"s must be a finite number, not {s!r}.")
        s = float(s)
        decayRate = self.__waitDecayRate()
        if not s < decayRate:
            raise ValueError(
                "s must be below the decay rate of the waiting time, "
                f"{decayRate!r}, not {s!r}."
            )
        if method == "asmussen":
            initDist, phGen = self.waitDistParameters(type=type)
            nPhases = phGen.shape[0]
            exitRates = -np.matmul(phGen, np.ones(nPhases))
            transform = np.matmul(
                initDist,
                np.linalg.solve(-s * np.identity(nPhases) - phGen, exitRates),
            )
            return float(1 - np.sum(initDist) + transform.item())
        else:
            theta = self.__ramaswamiSeries(type)["theta"]
            ratio = theta / (theta - s)
            return float(1 + s / (theta - s) * self.__ramaswamiSum(type, 1, ratio))

    def meanOccupancy(self, type: str = "actual") -> float:
        """
        Returns the mean number of customers in the system.

        Args:
            type (str, default="actual"): "actual" for the occupancy observed by
                arriving customers, or "virtual" for that observed by Poisson
                arrivals, i.e. the time average.

        Returns:
            float: The mean occupancy.

        Raises:
            ValueError: If type is unknown.
        """
        self.__checkType(type)
        if type == "actual":  # observed by the customers
            # the customers in service, plus the mean queue length
            c = self.queue.servers
            inService = (
                sum(k * self.probK(k) for k in range(1, c)) + c * self.probWait()
            )
            return inService + self.meanQueueLength(type="actual")
        else:  # observed by Poisson arrivals, by Little's law for the servers
            meanOcc = self.meanQueueLength(type="virtual") + (
                self.queue.meanInterServiceTime() / self.queue.meanInterArrivalTime()
            )
            return meanOcc

    def meanResponse(self, type: str = "actual") -> float:
        """
        Returns the mean response time, i.e. the mean time a customer spends in the
        system.

        Args:
            type (str, default="actual"): "actual" for the response time of
                arriving customers, or "virtual" for that of Poisson arrivals.

        Returns:
            float: The mean response time.

        Raises:
            ValueError: If type is unknown.
        """
        self.__checkType(type)
        if type == "actual":  # Little's law
            resp = (
                self.meanOccupancy(type="virtual") * self.queue.meanInterArrivalTime()
            )
            return resp
        else:  # the waiting time plus a service time
            return (
                self.meanWaitingTime(type="virtual") + self.queue.meanInterServiceTime()
            )

    def probWait(self, type: str = "actual") -> float:
        """
        Returns the probability of waiting.

        Args:
            type (str, default="actual"): "actual" for the probability observed by
                arriving customers, or "virtual" for that observed by Poisson
                arrivals.

        Returns:
            float: The probability of waiting.

        Raises:
            ValueError: If type is unknown.
        """
        self.__checkType(type)
        if type == "actual":  # observed by the customers
            return float(
                np.sum(self.__exitRateWeighted(self.__levelSumDist()))
                / self.arrivalRate
            )
        else:  # observed by Poisson arrivals
            l = len(self.ls.stateSpace)
            return 1 - np.sum(
                self.boundaryProb[0, 0 : (self.boundaryProb.shape[1] - l)]
            )

    def probEmpty(self, type: str = "actual") -> float:
        """
        Returns the probability that the system is empty.

        Args:
            type (str, default="actual"): "actual" for the probability observed by
                arriving customers, or "virtual" for that observed by Poisson
                arrivals.

        Returns:
            float: The probability that the system is empty.

        Raises:
            ValueError: If type is unknown.
        """
        self.__checkType(type)
        if type == "actual":  # observed by the customers
            return float(np.sum(self.__arrivalEpochDist(0)))
        else:  # observed by Poisson arrivals
            s = self.localState(0)
            return np.sum(self.boundaryProb[0, 0 : len(s)])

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
                first time it is needed and then reused. The parameters can be
                returned with waitDistParameters.
                "ramaswami" evaluates the waiting time by uniformization, with the
                coefficients of the series derived the first time they are needed
                and then reused. "brute" builds the QBD observed by the waiting
                customers, adds levels until the probability left out is below a
                tenth of eps and evaluates it by uniformization, truncated at eps;
                it is kept mainly for research purposes.

        Returns:
            float: The probability of waiting longer than t.

        Raises:
            TypeError: If t is not a number.
            ValueError: If t is negative or not finite, or type or method is
                unknown.
            RuntimeError: If the "ramaswami" or "brute" method does not reach the
                tolerance.
        """
        if method not in ("asmussen", "ramaswami", "brute"):
            raise ValueError(
                f"method must be 'asmussen', 'ramaswami' or 'brute', not {method!r}."
            )
        self.__checkType(type)
        if isinstance(t, bool) or not isinstance(t, numbers.Real):
            raise TypeError(f"t must be a number, not {t.__class__.__name__}.")
        if not 0 <= t < math.inf:
            raise ValueError(f"t must be a non-negative, finite number, not {t!r}.")
        t = float(t)
        if method == "asmussen":
            return 1 - self.__waitDistPH(type).getcumprob(t)
        elif method == "ramaswami":
            return self.__ramaswamiWaitDist(t, type)
        elif type == "actual":
            return self.__actualWaitDist(t)
        else:
            return self.__virtualWaitDist(t)

    def waitDistParameters(self, type: str = "actual") -> tuple:
        """
        Returns the parameters of the phase-type distribution of the waiting time,
        derived with Asmussen's method. The parameters are derived the first time
        this method or waitDist with method="asmussen" is called, and reused
        afterwards.

        Args:
            type (str, default="actual"): "actual" for the waiting time of arriving
                customers, or "virtual" for that of Poisson arrivals.

        Returns:
            tuple: The initial distribution (np.array, row vector) and the
                phase-type generator (np.array, matrix).

        Raises:
            ValueError: If type is unknown.
        """
        self.__checkType(type)
        waitPH = self.__waitDistPH(type)
        return (
            np.array(waitPH.getinitdist(), dtype=float),
            np.array(waitPH.getphasegen(), dtype=float),
        )

    def probK(self, k: int, type: str = "actual") -> float:
        """
        Returns the probability of observing k customers in the system.

        Args:
            k (int): The number of customers.
            type (str, default="actual"): "actual" for the probability observed by
                arriving customers, or "virtual" for that observed by Poisson
                arrivals.

        Returns:
            float: The probability of k customers.

        Raises:
            TypeError: If k is not a number.
            ValueError: If k is not a non-negative integer, or type is unknown.
        """
        self.__checkType(type)
        k = self.__fixScalar(k, "k", 0)
        if type == "actual":  # observed by the customers
            return float(np.sum(self.__arrivalEpochDist(k)))
        else:  # observed by Poisson arrivals
            return np.sum(self.localStateDist(k))

    def __checkType(self, type: str) -> None:
        """
        Checks that the type of a metric is "actual" or "virtual".

        Args:
            type (str): The type.

        Returns:
            None

        Raises:
            ValueError: If type is unknown.
        """
        if type not in ("actual", "virtual"):
            raise ValueError(f"type must be 'actual' or 'virtual', not {type!r}.")

    def __checkWaitMethod(self, method: str) -> None:
        """
        Checks that the method of a moment of the waiting time is "asmussen" or
        "ramaswami".

        Args:
            method (str): The method.

        Returns:
            None

        Raises:
            ValueError: If method is unknown.
        """
        if method not in ("asmussen", "ramaswami"):
            raise ValueError(
                f"method must be 'asmussen' or 'ramaswami', not {method!r}."
            )

    def __arrivalEpochDist(self, k: int) -> np.array:
        """
        Returns the distribution of the service state of level k at arrival epochs,
        i.e. the probability that an arriving customer finds k customers in the
        system and the servers in each service state. The arrival-epoch
        distribution of level k is x_k diag(t (x) e) / lambda, where x_k is the
        local state distribution of level k, t holds the exit rates of the
        inter-arrival time distribution and lambda is the arrival rate.

        Args:
            k (int): The level, i.e. the number of customers in the system.

        Returns:
            np.array: The probability of each service state (1-D array).
        """
        return self.__exitRateWeighted(self.localStateDist(k)) / self.arrivalRate

    def __exitRateWeighted(self, x: np.array) -> np.array:
        """
        Returns x (t (x) I) for a vector x over the states of a level, i.e. the
        probability of each arrival phase and service state weighted by the exit
        rate of the arrival phase and summed over the arrival phases.

        Args:
            x (np.array): A vector over the states of a level, with the arrival
                phase outermost (row vector).

        Returns:
            np.array: The weighted sum for each service state (1-D array).
        """
        exitRates = np.asarray(self.queue.arrivalExitRates, dtype=float).ravel()
        return np.matmul(
            exitRates, np.reshape(np.asarray(x, dtype=float), (exitRates.size, -1))
        )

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

    def __storeArrivalRate(self) -> None:
        """
        Computes the arrival rate from the solution of the QBD process,
        lambda = sum_k x_k (t (x) e), and stores it in the attribute arrivalRate.
        It equals one over the mean inter-arrival time up to the accuracy of the
        solution, and makes the arrival-epoch distribution sum to one.

        Returns:
            None
        """
        rate = np.sum(self.__exitRateWeighted(self.__levelSumDist()))
        for k in range(self.queue.servers):
            rate += np.sum(self.__exitRateWeighted(self.localStateDist(k)))
        self.arrivalRate = float(rate)

    def localStateDist(self, k: int) -> np.array:
        """
        Returns the local state distribution of level k, i.e. the probability of each
        state in the level.

        Args:
            k (int): The level, i.e. the number of customers in the system.

        Returns:
            np.array: The local state distribution (row vector).

        Raises:
            TypeError: If k is not a number.
            ValueError: If k is not a non-negative integer.
        """

        k = self.__fixScalar(k, "k", 0)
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
        else:
            ls = LocalStateSpace(self.queue)
            ls.generateStateSpace(0)
            l = len(ls.stateSpace)
            xk = self.boundaryProb[0, 0:l]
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

        Raises:
            TypeError: If k is not a number.
            ValueError: If k is not a non-negative integer.
        """

        k = self.__fixScalar(k, "k", 0)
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
            forwardMats.append(self.subMats.createForwardInhomMatrix(k))
            backwardMats.append(self.subMats.createBackwardInhomMatrix(k + 1))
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

        Raises:
            ValueError: If method is unknown.
            RuntimeError: If the power method does not converge.
        """

        if method not in ("gauss", "power"):
            raise ValueError(f"method must be 'gauss' or 'power', not {method!r}.")
        boundaryMat = self.__createBoundaryMatrix()

        if method == "gauss":
            # solve using gaussian elimination
            x = self.__gaussianElim(boundaryMat)
        else:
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
                fMat = self.subMats.createForwardInhomMatrix(i)
                lMat = self.queue.arrivalGenerator
                boundMat[0 : lMat.shape[0], 0 : lMat.shape[1]] = lMat
                boundMat[
                    0 : fMat.shape[0], lMat.shape[1] : (lMat.shape[1] + fMat.shape[1])
                ] = fMat
                dim_i += fMat.shape[0]
            elif i == self.queue.servers:
                bMat = self.subMats.createBackwardInhomMatrix(i)
                lMat = self.subMats.createCornerMatrix()
                boundMat[
                    dim_i : (dim_i + bMat.shape[0]), dim_j : (dim_j + bMat.shape[1])
                ] = bMat
                boundMat[
                    dim_i : (dim_i + lMat.shape[0]),
                    (dim_j + bMat.shape[1]) : (dim_j + bMat.shape[1] + lMat.shape[1]),
                ] = lMat
            else:
                fMat = self.subMats.createForwardInhomMatrix(i)
                bMat = self.subMats.createBackwardInhomMatrix(i)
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

    def __powerMethod(self, Q: np.array, maxIter: int = 100000) -> np.array:
        """
        Returns the stationary distribution of a generator, computed by the power
        method on the uniformized chain, starting from the uniform distribution.
        The iterations stop when the change in the distribution (the sum of the
        absolute changes) is below a tenth of eps, and so is the distance to the
        limit, estimated from the rate at which the changes shrink.

        Args:
            Q (np.array): The generator (matrix).
            maxIter (int, default=100000): The maximum number of iterations.

        Returns:
            np.array: The stationary distribution (column vector).

        Raises:
            RuntimeError: If the power method does not converge within maxIter
                iterations.
        """

        # create the P matrix
        qdiag = np.diag(Q)
        offset = 1e-3
        deltat = 1 / (np.max(np.abs(qdiag)) + offset)
        P = Q * deltat + np.identity(Q.shape[0])
        Pt = np.transpose(P)

        # initialize with the uniform distribution
        pi_new = np.full((Q.shape[0], 1), 1 / Q.shape[0])

        diff = np.inf
        dist = np.inf
        nIter = 0
        while not (diff <= 0.1 * self.eps and dist <= 0.1 * self.eps):
            nIter += 1
            if nIter > maxIter:
                raise RuntimeError(
                    f"The power method did not converge within {maxIter} iterations."
                )
            pi_old = np.copy(pi_new)
            # update
            pi_new = np.matmul(Pt, pi_old)
            # normalize
            sm = np.sum(pi_new, axis=0)
            pi_new = pi_new / sm
            # evaluate convergence: the change, and the distance to the limit
            # estimated as diff r / (1 - r), where r is the ratio of the changes
            diffOld = diff
            diff = np.sum(np.abs(pi_new - pi_old))
            if diff == 0:
                dist = 0.0
            else:
                ratio = diff / diffOld
                dist = diff * ratio / (1 - ratio) if ratio < 1 else np.inf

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

    def __actualWaitDist(self, t: float, maxLevels: int = 100000) -> float:
        """
        Returns the probability that an arriving customer waits longer than t units
        of time.

        Args:
            t (float): The time.
            maxLevels (int, default=100000): The maximum number of levels added.

        Returns:
            float: The probability of waiting longer than t.

        Raises:
            RuntimeError: If the probability left out is not below a tenth of eps
                within maxLevels levels.
        """

        # fundamental parameters
        pw = self.probWait(type="actual")

        # construct QBD observed by arriving customers that have to wait
        gamma_s = np.array([[1.0]])
        T_s = np.array([[-1.0]])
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
        subMats_s.createBackwardMatrix()
        subMats_s.createLocalMatrix()
        lMat = subMats_s.localMat + np.diag(np.sum(subMats_s.forwardMat, axis=1))
        bMat = subMats_s.backwardMat
        nSerStates = lMat.shape[0]

        # compute initial distribution, adding levels until the probability left
        # out is below a tenth of eps
        cm = 0
        ct = self.queue.servers - 1
        while (pw - cm) > 0.1 * self.eps:
            ct += 1
            if ct - self.queue.servers >= maxLevels:
                raise RuntimeError(
                    "The brute method did not reach the tolerance within "
                    f"{maxLevels} levels."
                )
            cm += np.sum(self.__arrivalEpochDist(ct))

        y = np.zeros((1, (ct - self.queue.servers + 1) * nSerStates))
        z = 0
        for k in range(self.queue.servers, ct + 1):
            y[0, z : z + nSerStates] = self.__arrivalEpochDist(k)
            z += nSerStates

        # employ uniformization
        uni = BlockUniformization(bMat, lMat, eps=self.eps)
        return uni.run(y, t)

    def __virtualWaitDist(self, t: float, maxLevels: int = 100000) -> float:
        """
        Returns the probability that a Poisson arrival waits longer than t units of
        time.

        Args:
            t (float): The time.
            maxLevels (int, default=100000): The maximum number of levels added.

        Returns:
            float: The probability of waiting longer than t.

        Raises:
            RuntimeError: If the probability left out is not below a tenth of eps
                within maxLevels levels.
        """

        # fundamental parameters
        l = len(self.ls.stateSpace)
        state = self.localState(self.queue.servers)
        xc = self.boundaryProb[
            0, (self.boundaryProb.shape[1] - l) : self.boundaryProb.shape[1]
        ]
        pw = self.probWait(type="virtual")

        # construct QBD observed by arriving customers that have to wait
        gamma_s = np.array([[1.0]])
        T_s = np.array([[-1.0]])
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
        subMats_s.createBackwardMatrix()
        subMats_s.createLocalMatrix()
        lMat = subMats_s.localMat + np.diag(np.sum(subMats_s.forwardMat, axis=1))
        bMat = subMats_s.backwardMat
        nSerStates = lMat.shape[0]

        # compute initial distribution, adding levels until the probability left
        # out is below a tenth of eps
        cm = 0
        ct = self.queue.servers - 1
        while (pw - cm) > 0.1 * self.eps:
            ct += 1
            if ct - self.queue.servers >= maxLevels:
                raise RuntimeError(
                    "The brute method did not reach the tolerance within "
                    f"{maxLevels} levels."
                )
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
        uni = BlockUniformization(bMat, lMat, eps=self.eps)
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
        is called (by waitDist or waitDistParameters), and are stored in the
        attribute waitPH.

        In all-busy time, let a be the distribution of the service state, pB the
        probability that all servers are busy, and T the matrix that solves
        T = Sc + H(T) Ac, where H(T) is the integral of exp(Tu) with respect to the
        inter-arrival time distribution. H(T) is derived from the QBD as
        (alpha (x) I)(-U)^-1 (t (x) I), where U = A1 + R A2. Then the actual waiting
        time is zero with probability 1-pB(a phi)/lambda, where phi = (T-Sc)e, and
        otherwise phase-type with initial distribution r_i = a_i phi_i / (a phi) and
        generator diag(a)^-1 T' diag(a) (time reversal). The virtual waiting time is
        matrix-exponential with initial vector pB a and matrix T. This last result
        is not stated in the references. It follows from the same argument: in
        all-busy time, the virtual waiting time has the same distribution as the
        time in system of the most recent customer to enter service. It agrees with
        the uniformization method to about 1e-11. T can have rows that sum to more
        than zero, so it is not always a phase-type generator, but the time reversal
        gives the same distribution: the virtual waiting time is phase-type with
        initial distribution pB a and generator diag(a)^-1 T' diag(a). Both
        distributions leave out the service states whose probability a is zero up
        to rounding (below 1e-12 times the largest).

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
            pWait = pB * np.dot(a, phi) / self.arrivalRate
            keep = a > 1e-12 * np.max(a)
            aKeep = a[keep]
            r = aKeep * phi[keep] / np.dot(aKeep, phi[keep])
            G = np.linalg.solve(
                np.diag(aKeep),
                np.matmul(np.transpose(T[np.ix_(keep, keep)]), np.diag(aKeep)),
            )

            self.waitPH = {
                "actual": ph.dist(initdist=(pWait * r)[np.newaxis, :], phgen=G),
                "virtual": ph.dist(initdist=(pB * aKeep)[np.newaxis, :], phgen=G),
            }
        return self.waitPH[type]

    def __ramaswamiWaitDist(
        self, t: float, type: str, maxTerms: int = 1000000
    ) -> float:
        """
        Returns the probability of waiting longer than t units of time, evaluated by
        uniformization of the service process while all servers are busy:

            P(W>t) = sum_n d_n exp(-theta t) (theta t)^n / n!.

        The coefficients d_n are those of __ramaswamiSeries. The series is cut at
        the first d_n below a tenth of eps.

        Args:
            t (float): The time.
            type (str): "actual" for the waiting time of arriving customers, or
                "virtual" for that of Poisson arrivals.
            maxTerms (int, default=1000000): The maximum number of terms in the
                series.

        Returns:
            float: The probability of waiting longer than t.

        Raises:
            RuntimeError: If d_n is not below a tenth of eps within maxTerms terms.

        References:
            Ramaswami, V., & Lucantoni, D. M. (1985). Algorithms for the
            multi-server queue with phase type service. Stochastic Models, 1(3),
            393-417.
        """

        series = self.__ramaswamiSeries(type)
        d = series["d"]
        n = 0
        while d[n] > 0.1 * self.eps:
            n += 1
            if n == len(d):
                self.__extendRamaswamiSeries(series, maxTerms)
        d = np.array(d[: n + 1])
        if t == 0:
            return d[0]
        return np.sum(d * poisson.pmf(np.arange(d.size), series["theta"] * t))

    def __ramaswamiSeries(self, type: str) -> dict:
        """
        Returns the uniformization series of the waiting time of the given type,
        starting it the first time it is needed. While all servers are busy, the
        service process is uniformized at rate theta, and

            P(W>t) = sum_n d_n exp(-theta t) (theta t)^n / n!,

        where d_n = x_c (I-R)^-1 H_n e, H_0 = F, H_{n+1} = H_n P + R H_n P0,
        P = I + Sc/theta and P0 = Ac/theta. F weights the arrival phases by their
        exit rates divided by the arrival rate ("actual") or by one ("virtual").
        The coefficients d_n do not depend on t. The series is stored in the
        attribute uniformizationTerms and extended by __extendRamaswamiSeries as far
        as a calculation needs. Far out in the series, d_n falls below the smallest
        floating-point number, so H_n is rescaled and log(d_n) is stored as well.

        Args:
            type (str): "actual" for the waiting time of arriving customers, or
                "virtual" for that of Poisson arrivals.

        Returns:
            dict: The series: theta ("theta"), the coefficients derived so far
                ("d") and their logarithms ("logd"), as lists, and the recursion:
                the matrices "H" (rescaled), "P", "P0" and "left", and the
                logarithm of the scale of H ("logScale").

        References:
            Ramaswami, V., & Lucantoni, D. M. (1985). Algorithms for the
            multi-server queue with phase type service. Stochastic Models, 1(3),
            393-417.
        """

        if type not in self.uniformizationTerms:
            Sc, Ac = self.__allBusyMatrices()
            nSerStates = Sc.shape[0]
            identS = np.identity(nSerStates)

            # the uniformized all-busy service process
            theta = np.max(-np.diag(Sc))
            P = identS + Sc / theta
            P0 = Ac / theta

            # weights of the arrival phases
            if type == "actual":
                weights = (
                    np.asarray(self.queue.arrivalExitRates, dtype=float)
                    / self.arrivalRate
                )
            else:
                weights = np.ones((self.queue.nPhasesArrival(), 1))
            H = np.kron(weights, identS)

            # the level sums, x_c (I-R)^-1
            left = self.__levelSumDist()
            d0 = np.matmul(np.matmul(left, H), np.ones(nSerStates)).item()
            self.uniformizationTerms[type] = {
                "theta": theta,
                "d": [d0],
                "logd": [math.log(d0) if d0 > 0 else -math.inf],
                "H": H,
                "P": P,
                "P0": P0,
                "left": left,
                "logScale": 0.0,
            }
        return self.uniformizationTerms[type]

    def __extendRamaswamiSeries(self, series: dict, maxTerms: int) -> None:
        """
        Derives the next coefficient d_n of a uniformization series and appends it
        to the series (see __ramaswamiSeries).

        Args:
            series (dict): The series.
            maxTerms (int): The maximum number of terms in the series.

        Returns:
            None

        Raises:
            RuntimeError: If the series already has maxTerms terms.
        """
        if len(series["d"]) >= maxTerms:
            raise RuntimeError(
                "The uniformization series did not reach the tolerance within "
                f"{maxTerms} terms."
            )
        R = self.subMats.neutsMat
        H = series["H"]
        H = np.matmul(H, series["P"]) + np.matmul(np.matmul(R, H), series["P0"])
        # rescale H before its elements fall below the smallest floating-point
        # number
        largest = np.max(H)
        if 0 < largest < 1e-200:
            H = H / largest
            series["logScale"] += math.log(largest)
        series["H"] = H
        value = np.matmul(np.matmul(series["left"], H), np.ones(H.shape[1])).item()
        if value > 0:
            series["logd"].append(math.log(value) + series["logScale"])
            series["d"].append(value * math.exp(series["logScale"]))
        else:
            series["logd"].append(-math.inf)
            series["d"].append(0.0)

    def __ramaswamiSum(
        self, type: str, k: int, ratio: float, maxTerms: int = 1000000
    ) -> float:
        """
        Returns the sum of the coefficients d_n of the uniformization series,
        weighted by (n+k-1)!/n! ratio^n:

            sum_n d_n (n+k-1)! / n! ratio^n,

        which gives the k'th moment of the waiting time (ratio=1) and the moment
        generating function (k=1). The sum stops once d_n is below a tenth of eps
        and the terms have started to decrease, when the part left out, estimated
        from the ratio q of the last two terms as term q/(1-q), is below a tenth of
        eps relative to the sum.

        Args:
            type (str): "actual" for the waiting time of arriving customers, or
                "virtual" for that of Poisson arrivals.
            k (int): The order of the moment.
            ratio (float): The ratio of the geometric weights.
            maxTerms (int, default=1000000): The maximum number of terms in the
                series.

        Returns:
            float: The weighted sum.

        Raises:
            RuntimeError: If the sum does not reach the tolerance within maxTerms
                terms, or the terms grow beyond the largest floating-point number.
        """

        series = self.__ramaswamiSeries(type)
        d = series["d"]
        logd = series["logd"]
        logRatio = math.log(ratio)
        logWeight = math.lgamma(k)  # the weight of n=0 is (k-1)!
        total = 0.0
        previous = 0.0
        n = 0
        while True:
            if n == len(d):
                self.__extendRamaswamiSeries(series, maxTerms)
            if n > 0:
                logWeight += logRatio + math.log((n + k - 1) / n)
            if logd[n] + logWeight > 700:
                raise RuntimeError(
                    "The terms of the uniformization series grow beyond the largest "
                    "floating-point number."
                )
            term = math.exp(logd[n] + logWeight)
            total += term
            if d[n] <= 0.1 * self.eps:
                if term == 0:
                    return total
                q = term / previous if previous > 0 else math.inf
                if q < 1 and term * q / (1 - q) <= 0.1 * self.eps * total:
                    return total
            previous = term
            n += 1

    def __waitDecayRate(self) -> float:
        """
        Returns the decay rate of the waiting time, -max Re(eig(G)), where G is the
        generator of its phase-type distribution (the same for both types). The
        moment generating function of the waiting time is finite below the decay
        rate. It is derived the first time it is needed and stored in the attribute
        decayRate.

        Returns:
            float: The decay rate.
        """
        if self.decayRate is None:
            phGen = self.waitDistParameters(type="actual")[1]
            self.decayRate = float(-np.max(np.linalg.eigvals(phGen).real))
        return self.decayRate

    def __fixVector(self, vec: np.array, name: str) -> np.array:
        """
        Converts an input vector to a NumPy row vector of floats.

        Args:
            vec (np.array): The vector, as a list or a NumPy array/matrix with one
                row or one column.
            name (str): The name of the input, used in the error messages.

        Returns:
            np.array: The row vector (2-D array with one row).

        Raises:
            ValueError: If the input is not a non-empty vector of finite numbers.
        """
        try:
            vec = np.array(vec, dtype=float)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a vector of numbers.") from None
        if vec.ndim not in (1, 2) or (vec.ndim == 2 and 1 not in vec.shape):
            raise ValueError(
                f"{name} must be a vector (one row or one column), not of shape "
                f"{vec.shape}."
            )
        if vec.size == 0 or not np.all(np.isfinite(vec)):
            raise ValueError(f"{name} must hold one or more finite numbers.")
        return vec.reshape(1, -1)

    def __fixMatrix(self, mat: np.array, name: str) -> np.array:
        """
        Converts an input matrix to a square NumPy array of floats.

        Args:
            mat (np.array): The matrix, as a list of lists or a NumPy array/matrix.
            name (str): The name of the input, used in the error messages.

        Returns:
            np.array: The matrix (2-D array).

        Raises:
            ValueError: If the input is not a non-empty square matrix of finite
                numbers.
        """
        try:
            mat = np.array(mat, dtype=float)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a matrix of numbers.") from None
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError(
                f"{name} must be a square matrix, not of shape {mat.shape}."
            )
        if mat.size == 0 or not np.all(np.isfinite(mat)):
            raise ValueError(f"{name} must hold one or more finite numbers.")
        return mat

    def __fixScalar(self, n: int, name: str, minimum: int) -> int:
        """
        Converts an input scalar to an integer of at least minimum. A float is
        accepted if it is a whole number.

        Args:
            n (int): The scalar.
            name (str): The name of the input, used in the error messages.
            minimum (int): The smallest value allowed.

        Returns:
            int: The scalar.

        Raises:
            TypeError: If the input is not a number.
            ValueError: If the input is not a whole number of at least minimum.
        """
        if isinstance(n, bool) or not isinstance(n, numbers.Real):
            raise TypeError(f"{name} must be an integer, not {n.__class__.__name__}.")
        if not float(n).is_integer() or n < minimum:
            raise ValueError(
                f"{name} must be an integer of at least {minimum}, not {n!r}."
            )
        return int(n)

    def __checkPhaseType(self, dist: np.array, gen: np.array, name: str) -> None:
        """
        Checks that an initial distribution and a phase-type generator define a
        phase-type distribution: the initial distribution is non-negative and sums
        to one (within 1e-9), the off-diagonal elements of the generator are
        non-negative, its diagonal elements are negative, its rows sum to at most
        zero (within 1e-12 times the diagonal element, for rounding), and every
        phase can reach absorption (so the generator is non-singular).

        Args:
            dist (np.array): The initial distribution (row vector).
            gen (np.array): The phase-type generator (matrix).
            name (str): The name of the distribution, used in the error messages.

        Returns:
            None

        Raises:
            ValueError: If the parameters do not define a phase-type distribution.
        """
        if dist.shape[1] != gen.shape[0]:
            raise ValueError(
                f"The {name} initial distribution has {dist.shape[1]} elements, "
                f"but the {name} generator has {gen.shape[0]} rows and columns."
            )
        if np.any(dist < 0) or abs(np.sum(dist) - 1) > 1e-9:
            raise ValueError(
                f"The {name} initial distribution must be non-negative and sum to one."
            )
        offDiagonal = gen - np.diag(np.diag(gen))
        exitRates = -np.sum(gen, axis=1)
        # rounding error allowed in the row sums
        tolerance = 1e-12 * np.abs(np.diag(gen))
        if (
            np.any(offDiagonal < 0)
            or np.any(np.diag(gen) >= 0)
            or np.any(exitRates < -tolerance)
        ):
            raise ValueError(
                f"The {name} generator must have non-negative off-diagonal elements, "
                "negative diagonal elements and rows summing to at most zero."
            )
        # the phases that can reach absorption, directly or through other phases
        absorbing = exitRates > tolerance
        for _ in range(gen.shape[0]):
            absorbing = absorbing | np.any((offDiagonal > 0) & absorbing, axis=1)
        if not np.all(absorbing):
            raise ValueError(
                f"Every phase of the {name} generator must be able to reach "
                "absorption."
            )

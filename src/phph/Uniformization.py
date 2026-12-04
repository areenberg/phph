import math
import numpy as np


class Uniformization:
    """
    Evaluates the state distribution of a continuous-time Markov chain after t
    units of time using uniformization.
    """

    def __init__(
        self,
        initDist: np.array,
        tranMat: np.array,
        uniRate: float = -1,
        eps: float = 1e-9,
    ) -> None:
        """
        Initializes the uniformization object.

        Args:
            initDist (np.array): The initial distribution (row vector).
            tranMat (np.array): The transition rate matrix (matrix).
            uniRate (float, default=-1): The uniformization rate. Computed from
                tranMat when negative.
            eps (float, default=1e-9): The truncation tolerance.
        """
        self.eps = eps
        self.tranMat = tranMat
        self.initDist = initDist

        # set the uniformization rate
        if uniRate < 0:
            self.uniRate = self.uniformRate()
        else:
            self.uniRate = uniRate
        # create the stochastic matrix
        self.PMat = self.stochMat()

    def uniformRate(self) -> float:
        """
        Returns the uniformization rate, i.e. the largest absolute diagonal element
        of the transition rate matrix.

        Returns:
            float: The uniformization rate.
        """
        return np.max(np.abs(np.diag(self.tranMat)))

    def stochMat(self) -> np.array:
        """
        Returns the stochastic matrix of the uniformized chain.

        Returns:
            np.array: The stochastic matrix (matrix).
        """
        return np.add(
            self.tranMat * (1.0 / self.uniRate), np.identity(self.tranMat.shape[0])
        )

    def numbIter(self, t: float) -> int:
        """
        Returns the number of terms needed in the uniformization series to reach
        the truncation tolerance.

        Args:
            t (float): The time.

        Returns:
            int: The number of terms.
        """
        sigma = 1
        si = 1
        K = 0
        unit = self.uniRate * t
        tol = (1 - self.eps) * math.exp(unit)
        while sigma < tol:
            si = si * ((unit) / (K + 1))
            sigma = sigma + si
            K += 1
        return K

    def run(self, t: float) -> np.array:
        """
        Returns the state distribution after t units of time. Splits the time into
        shorter steps when exp(-rate*t) would underflow.

        Args:
            t (float): The time.

        Returns:
            np.array: The state distribution (row vector).
        """

        # evaluate risk that self.uniRate*t will lead to underflow
        tUnderflow = 70.0 / self.uniRate
        steps = 1
        tvec = np.array([t])
        if t > tUnderflow:
            steps = math.ceil(t / tUnderflow)
            tvec = np.zeros(steps)
            if steps > 1:
                for i in range(steps - 1):
                    tvec[i] = tUnderflow
            tvec[steps - 1] = t - tUnderflow * (steps - 1)

        # initialize
        self.newDist = np.copy(self.initDist)
        y = np.copy(self.initDist)

        for stp in range(steps):
            # get number of iterations
            unit = self.uniRate * tvec[stp]
            K = self.numbIter(tvec[stp])
            # iterate
            for k in range(1, K + 1):
                y = np.matmul(y, self.PMat * (unit / k))
                self.newDist = self.newDist + y
            # finalize
            self.newDist = self.newDist * math.exp(-unit)

            if stp < (steps - 1):
                y = np.copy(self.newDist)

        return self.newDist

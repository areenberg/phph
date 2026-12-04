import math
import numpy as np


class Queue:
    """
    The fundamental characteristics of the queue: the phase-type distributions
    of the inter-arrival and service times, and the number of servers.
    """

    def __init__(
        self,
        arrivalInitDistribution: np.array,
        arrivalGenerator: np.array,
        serviceInitDistribution: np.array,
        serviceGenerator: np.array,
        servers: int,
        checkStability: bool = True,
    ) -> None:
        """
        Initializes the queue and, unless disabled, checks that it is stable.

        Args:
            arrivalInitDistribution (np.array): Initial distribution of the
                inter-arrival time distribution (row vector).
            arrivalGenerator (np.array): Phase-type generator of the inter-arrival
                time distribution (matrix).
            serviceInitDistribution (np.array): Initial distribution of the service
                time distribution (row vector).
            serviceGenerator (np.array): Phase-type generator of the service time
                distribution (matrix).
            servers (int): The number of servers.
            checkStability (bool, default=True): If True, checks that the queue
                is stable and prints an error if it is not. Set to False for the
                internal queues used to evaluate the waiting time distribution,
                which need not be stable.
        """

        # Parameters for the arrival process
        self.arrivalInitDistribution = arrivalInitDistribution
        self.arrivalGenerator = arrivalGenerator
        self.arrivalExitRates = -np.sum(arrivalGenerator, axis=1)
        # Parameters for the service process
        self.serviceInitDistribution = serviceInitDistribution
        self.serviceGenerator = serviceGenerator
        self.serviceExitRates = -np.sum(serviceGenerator, axis=1)
        # number of servers
        self.servers = servers
        # check parameters
        self.feasible = True
        if checkStability:
            self.checkParameters()

    def checkParameters(self) -> None:
        """
        Checks that the queue is stable, i.e. that the arrival rate is less than the
        service rate times the number of servers. Sets the attribute feasible to False
        and prints an error if it is not.

        Returns:
            None
        """
        arrivalRate = 1 / self.meanInterArrivalTime()
        serviceRate = 1 / self.meanInterServiceTime()
        if arrivalRate >= serviceRate * self.servers:
            self.feasible = False
            print(
                "Error: The model is infeasible since arrivalRate > serviceRate x servers"
            )
            print(
                "arrivalRate / (serviceRate x servers) =",
                arrivalRate / (serviceRate * self.servers),
            )

    def nPhasesArrival(self) -> int:
        """
        Returns the number of phases in the inter-arrival time distribution.

        Returns:
            int: The number of arrival phases.
        """
        return self.arrivalGenerator.shape[0]

    def nPhasesService(self) -> int:
        """
        Returns the number of phases in the service time distribution.

        Returns:
            int: The number of service phases.
        """
        return self.serviceGenerator.shape[0]

    def meanInterArrivalTime(self) -> float:
        """
        Returns the mean inter-arrival time.

        Returns:
            float: The mean inter-arrival time.
        """
        y = -np.matmul(
            self.arrivalInitDistribution, np.linalg.inv(self.arrivalGenerator)
        ).sum()
        return y

    def varianceInterArrivalTime(self) -> float:
        """
        Returns the variance of the inter-arrival time.

        Returns:
            float: The variance of the inter-arrival time.
        """
        y = 2 * (
            np.matmul(
                self.arrivalInitDistribution,
                np.linalg.matrix_power(self.arrivalGenerator, -2),
            ).sum()
        ) - math.pow(
            np.matmul(
                self.arrivalInitDistribution, np.linalg.inv(self.arrivalGenerator)
            ).sum(),
            2,
        )
        return y

    def meanInterServiceTime(self) -> float:
        """
        Returns the mean service time.

        Returns:
            float: The mean service time.
        """
        y = -np.matmul(
            self.serviceInitDistribution, np.linalg.inv(self.serviceGenerator)
        ).sum()
        return y

    def varianceInterServiceTime(self) -> float:
        """
        Returns the variance of the service time.

        Returns:
            float: The variance of the service time.
        """
        y = 2 * (
            np.matmul(
                self.serviceInitDistribution,
                np.linalg.matrix_power(self.serviceGenerator, -2),
            ).sum()
        ) - math.pow(
            np.matmul(
                self.serviceInitDistribution, np.linalg.inv(self.serviceGenerator)
            ).sum(),
            2,
        )
        return y

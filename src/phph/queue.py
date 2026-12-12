import numpy as np
import phasedist as ph


class _queue:
    """
    The fundamental characteristics of the queue: the phase-type distributions
    of the inter-arrival and service times, and the number of servers. The two
    distributions are stored as phasedist distributions in the attributes
    arrivaldist and servicedist.
    """

    def __init__(
        self,
        arrivalinitdist: np.array,
        arrivalphgen: np.array,
        serviceinitdist: np.array,
        servicephgen: np.array,
        servers: int,
        checkstability: bool = True,
    ) -> None:
        """
        Initializes the queue and, unless disabled, checks that it is stable.

        Args:
            arrivalinitdist (np.array): Initial distribution of the
                inter-arrival time distribution (row vector).
            arrivalphgen (np.array): Phase-type generator of the inter-arrival
                time distribution (matrix).
            serviceinitdist (np.array): Initial distribution of the service
                time distribution (row vector).
            servicephgen (np.array): Phase-type generator of the service time
                distribution (matrix).
            servers (int): The number of servers.
            checkstability (bool, default=True): If True, checks that the queue
                is stable. Set to False for the internal queues used to evaluate the
                waiting time distribution, which need not be stable.

        Raises:
            ValueError: If checkstability is True and the queue is unstable.
        """

        # Parameters for the arrival process
        self.arrivalinitdist = arrivalinitdist
        self.arrivalphgen = arrivalphgen
        self.arrivaldist = ph.dist(initdist=arrivalinitdist, phgen=arrivalphgen)
        self.arrivalexitrates = np.reshape(
            np.asarray(self.arrivaldist.getexitrates(), dtype=float), (-1, 1)
        )
        # Parameters for the service process
        self.serviceinitdist = serviceinitdist
        self.servicephgen = servicephgen
        self.servicedist = ph.dist(initdist=serviceinitdist, phgen=servicephgen)
        self.serviceexitrates = np.reshape(
            np.asarray(self.servicedist.getexitrates(), dtype=float), (-1, 1)
        )
        # number of servers
        self.servers = servers
        # check parameters
        if checkstability:
            self.__checkparameters()

    def nphasesarrival(self) -> int:
        """
        Returns the number of phases in the inter-arrival time distribution.

        Returns:
            int: The number of arrival phases.
        """
        return self.arrivalphgen.shape[0]

    def nphasesservice(self) -> int:
        """
        Returns the number of phases in the service time distribution.

        Returns:
            int: The number of service phases.
        """
        return self.servicephgen.shape[0]

    def meaninterarrivaltime(self) -> float:
        """
        Returns the mean inter-arrival time.

        Returns:
            float: The mean inter-arrival time.
        """
        return self.arrivaldist.getmean()

    def varianceinterarrivaltime(self) -> float:
        """
        Returns the variance of the inter-arrival time.

        Returns:
            float: The variance of the inter-arrival time.
        """
        return self.arrivaldist.getvar()

    def meaninterservicetime(self) -> float:
        """
        Returns the mean service time.

        Returns:
            float: The mean service time.
        """
        return self.servicedist.getmean()

    def varianceinterservicetime(self) -> float:
        """
        Returns the variance of the service time.

        Returns:
            float: The variance of the service time.
        """
        return self.servicedist.getvar()

    def __checkparameters(self) -> None:
        """
        Checks that the queue is stable, i.e. that the arrival rate is less than the
        service rate times the number of servers.

        Returns:
            None

        Raises:
            ValueError: If the queue is unstable.
        """
        arrivalRate = 1 / self.meaninterarrivaltime()
        serviceRate = 1 / self.meaninterservicetime()
        load = arrivalRate / (serviceRate * self.servers)
        if not load < 1:
            raise ValueError(
                "The queue is unstable, since arrivalRate / (serviceRate x servers) "
                f"= {load:.10g} is not below one."
            )

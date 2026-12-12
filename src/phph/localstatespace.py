import numpy as np
from scipy.special import comb
from phph.queue import _queue


class _localstatespace:
    """
    Generates and compares the states of a level in the quasi-birth-death (QBD)
    process. A state is a list [s, i], where s holds the number of busy servers
    in each service phase (np.array) and i is the phase of the arrival process
    (int).
    """

    def __init__(self, queue: _queue) -> None:
        """
        Initializes the local state space.

        Args:
            queue (_queue): The queue the state space belongs to.
        """
        self.queue = queue

    def generatestatespace(self, l: int) -> None:
        """
        Generates the states of level l by combining every service state with every
        arrival phase. The states are stored in the attribute statespace.

        Args:
            l (int): The level, i.e. the number of customers in the system.

        Returns:
            None
        """

        # the local state space
        self.statespace = []
        # service level state space
        s = self.servicestatespace(l)

        # combine arrival state with service level
        # state space
        for i in range(self.queue.nphasesarrival()):
            for j in range(self.servicespacesize(l)):
                self.statespace.append([s[j,], i])

    def servicespacesize(self, l: int) -> int:
        """
        Returns the number of service states at level l, i.e. the number of ways the
        busy servers can be distributed over the service phases.

        Args:
            l (int): The level, i.e. the number of customers in the system.

        Returns:
            int: The number of service states.
        """

        if l >= self.queue.servers:
            z = comb(
                self.queue.servers + self.queue.nphasesservice() - 1,
                self.queue.nphasesservice() - 1,
                exact=True,
            )
        else:
            z = comb(
                l + self.queue.nphasesservice() - 1,
                self.queue.nphasesservice() - 1,
                exact=True,
            )

        return z

    def servicestatespace(self, l: int) -> np.array:
        """
        Returns the service states at level l. Each row holds the number of busy
        servers in each service phase.

        Args:
            l (int): The level, i.e. the number of customers in the system.

        Returns:
            np.array: The service states (matrix with one row per state).
        """

        if l >= self.queue.servers:
            x = self.queue.servers
        else:
            x = l

        size = self.servicespacesize(l)
        d = (size, self.queue.nphasesservice())
        s = np.zeros(d)
        s[0, 0] = x
        if size > 1:
            smAll = 0
            for i in range(1, size):
                s[i,] = s[i - 1,]
                sw = 1
                for j in reversed(range(1, self.queue.nphasesservice())):
                    if sw == 1 and smAll < x:
                        s[i, j] = s[i - 1, j] + 1
                        smAll += 1
                        sw = 0
                    elif sw == 1:
                        smAll -= s[i - 1, j]
                        s[i, j] = 0
                        sw = 1
                s[i, 0] = x - smAll
        return s

    def servicejumpone(self, s1: list, s2: list) -> list:
        """
        Returns the start and end phase of a server changing phase between the
        states s1 and s2, which must have the same arrival phase.

        Args:
            s1 (list): The state before the jump.
            s2 (list): The state after the jump.

        Returns:
            list: The start and end phase of the server, or [-1, -1] if the states
                do not differ by exactly one server changing phase.
        """

        if s1[1] - s2[1] == 0:
            diff = s2[0] - s1[0]
            nn = 0
            nneg = 0
            npos = 0
            nneg_idx = -1
            npos_idx = -1
            for i in range(len(diff)):
                if diff[i] == 0:
                    nn += 1
                elif diff[i] == -1:
                    nneg += 1
                    nneg_idx = i
                elif diff[i] == 1:
                    npos += 1
                    npos_idx = i

            if npos == 1 and nneg == 1 and (nn + npos + nneg) == len(diff):
                return [nneg_idx, npos_idx]
            else:
                return [-1, -1]
        else:
            return [-1, -1]

    def serviceincreaseone(self, s1: list, s2: list) -> int:
        """
        Returns the phase of the server that becomes busy between the states s1
        and s2.

        Args:
            s1 (list): The state before the jump.
            s2 (list): The state after the jump.

        Returns:
            int: The phase of the new busy server, or -1 if s2 does not have exactly
                one more busy server than s1.
        """

        diff = s2[0] - s1[0]
        nn = 0
        npos = 0
        npos_idx = -1
        for i in range(len(diff)):
            if diff[i] == 0:
                nn += 1
            elif diff[i] == 1:
                npos += 1
                npos_idx = i

        if npos == 1 and (nn + npos) == len(diff):
            return npos_idx
        else:
            return -1

    def servicereduceone(self, s1: list, s2: list) -> int:
        """
        Returns the phase of the server that becomes idle between the states s1 and
        s2, which must have the same arrival phase.

        Args:
            s1 (list): The state before the jump.
            s2 (list): The state after the jump.

        Returns:
            int: The phase of the server becoming idle, or -1 if the arrival phases
                differ or s2 does not have exactly one less busy server than s1.
        """

        if s1[1] - s2[1] == 0:
            diff = s2[0] - s1[0]
            nn = 0
            nneg = 0
            nneg_idx = -1
            for i in range(len(diff)):
                if diff[i] == 0:
                    nn += 1
                elif diff[i] == -1:
                    nneg += 1
                    nneg_idx = i

            if nneg == 1 and (nn + nneg) == len(diff):
                return nneg_idx
            else:
                return -1
        else:
            return -1

    def arrivaljumpone(self, s1: list, s2: list) -> list:
        """
        Returns the start and end phase of the arrival process between the states s1
        and s2, which must have the same service state.

        Args:
            s1 (list): The state before the jump.
            s2 (list): The state after the jump.

        Returns:
            list: The start and end phase of the arrival process, or [-1, -1] if the
                service states differ.
        """

        diff = s2[0] - s1[0]
        nn = 0
        for i in range(len(diff)):
            if diff[i] == 0:
                nn += 1
        if nn == len(diff):
            return [s1[1], s2[1]]
        else:
            return [-1, -1]

    def nochange(self, s1: list, s2: list) -> bool:
        """
        Checks whether the states s1 and s2 are the same.

        Args:
            s1 (list): The first state.
            s2 (list): The second state.

        Returns:
            bool: True if neither the servers nor the arrival process differ in
                phase; otherwise False.
        """

        diff = s2[0] - s1[0]
        nn = 0
        for i in range(len(diff)):
            if diff[i] == 0:
                nn += 1
        if nn == len(diff) and (s1[1] - s2[1]) == 0:
            return True
        else:
            return False

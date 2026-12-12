<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/areenberg/phph/main/images/phph_logo_dark.png">
  <img src="https://raw.githubusercontent.com/areenberg/phph/main/images/phph_logo.png" alt="PhPh logo" width="320">
</picture>

[![PyPI](https://img.shields.io/pypi/v/phph?logo=pypi&logoColor=white)](https://pypi.org/project/phph/)
[![Python](https://img.shields.io/pypi/pyversions/phph?logo=python&logoColor=white)](https://pypi.org/project/phph/)
[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/areenberg/phph/blob/main/LICENSE)

PhPh is a Python package for evaluating PH/PH/c queueing systems, i.e. multi-server queues where both the inter-arrival times and the service times follow phase-type (PH) distributions.

## Features

* Evaluate multi-server queues with any phase-type inter-arrival and service time distribution.
* Solve the queue exactly as a quasi-birth-death (QBD) process, to a tolerance of your choice.
* Compute the waiting time distribution, together with the mean, variance, higher moments and moment generating function of the waiting time.
* Get the waiting time distribution as a phase-type distribution, ready for further evaluation in [PhaseDist](https://github.com/areenberg/phasedist).
* Compute the mean queue length, occupancy and response time, and the probability of waiting, of an empty system and of *k* customers in the system.
* View every metric as observed by *actual* arriving customers or by *virtual* Poisson arrivals, i.e. as a time average.

## Installation

Install directly from PyPI with:

```
pip install phph
```

## Quick start guide

The following shows how to use PhPh for evaluating an E<sub>2</sub>/H<sub>3</sub>/5 queue, i.e. a queue with Erlang distributed inter-arrival times, hyper-exponentially distributed service times and 5 servers.

(1) Start by loading PhPh (and NumPy) and specifying the number of servers and the inter-arrival and service time distributions.

```python
#Import packages
import phph
import numpy as np

#Set the server capacity
servers = 5

#ARRIVAL PARAMETERS - Example of Erlang distribution

#Initial distribution
arrivalinitdist = np.array([1,0])

#Phase-type generator
arrivalphgen = np.array([[-12,12],
                         [0,-12]])

#SERVICE PARAMETERS - Example of hyper-exponential distribution

#Initial distribution
serviceinitdist = np.array([(1/3),(1/2),(1/6)])

#Phase-type generator
servicephgen = np.array([[-2,0,0],
                         [0,-1,0],
                         [0,0,-6]])
```

(2) Create the model object.

```python
mdl = phph.model(arrivalinitdist,arrivalphgen,
                 serviceinitdist,servicephgen,
                 servers)
```

(3) Use the object `mdl` to compute the performance metrics. In the following, we calculate the expected waiting time, the expected occupancy, and the probability of waiting.

```python
#Expected waiting time
print(mdl.meanwaitingtime())
#0.455024

#Expected occupancy
print(mdl.meanoccupancy())
#6.656040

#Probability of waiting
print(mdl.probwait())
#0.562802
```

Find the complete example in the file `examples/queue_example.py`.

## How PhPh works

PhPh models the queue as a QBD process (Neuts, 1981; Latouche & Ramaswami, 1999), where the level is the number of customers in the system. The phase holds the phase of the arrival process and the number of busy servers in each service phase, as in Ramaswami and Lucantoni (1985). PhPh builds on the following methods:

* **Neuts' matrix R** is derived by the logarithmic reduction algorithm of Latouche and Ramaswami (1993), based on an implementation by B. F. Nielsen, or by successive substitution (Stewart, 2009).
* **The boundary probabilities** of the levels below the number of servers are derived through the level-dependent matrices R<sub>k</sub> of Baumann and Sandmann (2010), or by Gaussian elimination or the power method (Stewart, 2009).
* **The waiting time distribution** is derived by Asmussen's method, which represents the waiting time as a phase-type distribution (Asmussen & O'Cinneide, 1998; Asmussen & Møller, 2001), building on Sengupta (1989). Alternatively, it is derived by the uniformization series of Ramaswami and Lucantoni (1985).

The test suite checks PhPh against exact results for the M/M/c queue and against the published tables of de Smit (1983) and Groenevelt, van Hoorn and Tijms (1984).

## Documentation

The documentation can be found in the [wiki for PhPh](https://github.com/areenberg/phph/wiki).

## License

PhPh is released under the [MIT License](https://github.com/areenberg/phph/blob/main/LICENSE).

## References

Asmussen, S., & Møller, J. R. (2001). Calculation of the steady state waiting time distribution in GI/PH/c and MAP/PH/c queues. *Queueing Systems*, 37, 9-29. https://doi.org/10.1023/A:1011083915877

Asmussen, S., & O'Cinneide, C. A. (1998). Representations for matrix-geometric and matrix-exponential steady-state distributions with applications to many-server queues. *Stochastic Models*, 14(1-2), 369-387. https://doi.org/10.1080/15326349808807477

Baumann, H., & Sandmann, W. (2010). Numerical solution of level dependent quasi-birth-and-death processes. *Procedia Computer Science*, 1(1), 1561-1569.

de Smit, J. H. A. (1983). A numerical solution for the multi-server queue with hyper-exponential service times. *Operations Research Letters*, 2(5), 217-224. https://doi.org/10.1016/0167-6377(83)90028-7

Groenevelt, H., van Hoorn, M. H., & Tijms, H. C. (1984). Tables for M/G/c queuing systems with phase-type service. *European Journal of Operational Research*, 16, 257-269. https://doi.org/10.1016/0377-2217(84)90079-1

Latouche, G., & Ramaswami, V. (1993). A logarithmic reduction algorithm for quasi-birth-death processes. *Journal of Applied Probability*, 30(3), 650-674. https://doi.org/10.1017/S0021900200044387

Latouche, G., & Ramaswami, V. (1999). *Introduction to Matrix Analytic Methods in Stochastic Modeling*. SIAM.

Neuts, M. F. (1981). *Matrix-Geometric Solutions in Stochastic Models: An Algorithmic Approach*. Johns Hopkins University Press.

Ramaswami, V., & Lucantoni, D. M. (1985). Algorithms for the multi-server queue with phase type service. *Stochastic Models*, 1(3), 393-417. https://doi.org/10.1080/15326348508807020

Sengupta, B. (1989). Markov processes whose steady state distribution is matrix-exponential with an application to the GI/PH/1 queue. *Advances in Applied Probability*, 21(1), 159-180. https://doi.org/10.2307/1427202

Stewart, W. J. (2009). *Probability, Markov Chains, Queues, and Simulation*. Princeton University Press.

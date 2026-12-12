# PhPh: A Python package for PH/PH/c queueing systems
 
PhPh is a Python package for evaluating PH/PH/c queueing systems.

## Features

* Available on PyPI.
* Allows for evaluation of multiserver models containing any Phase-type (PH) inter-arrival and service-time distribution.
* Returns fundamental performance metrics such as the expected waiting time, expected occupancy, and the probability of waiting longer than *t* units of time.  
* Users can choose to view the metrics observed by *actual* arriving customers or *virtual* Poisson arrivals.

# Quick start guide

The following shows how to get quickly started with PhPh.

## Installation

Download and install PhPh directly from PyPI. 

```
pip install phph
```

## Usage

Start by specifying the inter-arrival and service-time distributions.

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

Now, create the model object.

```python
mdl = phph.model(arrivalinitdist,arrivalphgen,
                 serviceinitdist,servicephgen,
                 servers)
```

We can now use the object `mdl` to return various performance metrics. In the following, we calculate the expected waiting time, the expected occupancy, and the probability of waiting.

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

# Classes and methods

The following shows how to create the model and provides a list of all available performance metrics.

## Model class

Create the model object with:

```python
mdl = phph.model(arrivalinitdist,arrivalphgen,
                 serviceinitdist,servicephgen,
                 servers)
```

* `arrivalinitdist` is a NumPy array defining the initial distribution of the PH distribution associated with **arrivals**.
* `arrivalphgen` is a square NumPy array defining the PH generator of the distribution associated with **arrivals**.
* `serviceinitdist` is a NumPy array defining the initial distribution of the PH distribution associated with **services**.
* `servicephgen` is a square NumPy array defining the PH generator of the distribution associated with **services**.
* `servers` is a non-zero positive integer and defines the number of servers in the queueing system.

## Performance metrics

* `mdl.meanwaitingtime(type="actual",method="little")`. Returns the expected waiting time. Choose between `"actual"` (default) and `"virtual"` using the argument `type`, and between `"little"` (default, Little's law), `"asmussen"` and `"ramaswami"` using the argument `method`. Little's law only applies to `"actual"`, so for `"virtual"` the method `"little"` gives the same result as `"asmussen"`.
* `mdl.varwaitingtime(type="actual",method="asmussen")`. Returns the variance of the waiting time. Choose between `"actual"` (default) and `"virtual"` using the argument `type`, and between `"asmussen"` (default) and `"ramaswami"` using the argument `method`.
* `mdl.meanresponse(type="actual")`. Returns the expected total time in the system. Choose between `"actual"` (default) and `"virtual"` using the argument `type`.
* `mdl.probwait(type="actual")`. Returns the probability of waiting. Choose between `"actual"` (default) and `"virtual"` using the argument `type`. 
* `mdl.probempty(type="actual")`. Returns the probability that the system is empty. Choose between `"actual"` (default) and `"virtual"` using the argument `type`.
* `mdl.probk(k,type="actual")`. Returns the probability of observing `k` customers in the system on arrival. Choose between `"actual"` (default) and `"virtual"` using the argument `type`.
* `mdl.waitdist(t,type="actual")`. Returns the probability of waiting more than `t` time units. Choose between `"actual"` (default) and `"virtual"` using the argument `type`.
* `mdl.meanqueuelength(type="actual")`. Returns the expected length of the queue. Choose between `"actual"` (default) and `"virtual"` using the argument `type`.
* `mdl.meanoccupancy(type="actual")`. Returns the expected occupancy. Choose between `"actual"` (default) and `"virtual"` using the argument `type`.

## Other output

* `mdl.localstatedist(k)`. Returns the local state distribution of level `k`.
* `mdl.localstate(k)`. Returns the definition of the local state space of level `k`.
* `mdl.waitdistparameters(type="actual")`. Returns the parameters of the waiting time PH distribution. Note the initial distribution sums to the probability of waiting. Choose between `"actual"` (default) and `"virtual"` using the argument `type`.
* `mdl.waitmoment(k,type="actual",method="asmussen")`. Returns the `k`th moment of the waiting time, E[W^k]. Choose between `"actual"` (default) and `"virtual"` using the argument `type`, and between `"asmussen"` (default) and `"ramaswami"` using the argument `method`.
* `mdl.waitmgf(s,type="actual",method="asmussen")`. Returns the moment generating function of the waiting time, E[exp(sW)], for `s` below the decay rate of the waiting time distribution (negative `s` gives the Laplace-Stieltjes transform). Choose between `"actual"` (default) and `"virtual"` using the argument `type`, and between `"asmussen"` (default) and `"ramaswami"` using the argument `method`.

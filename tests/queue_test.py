# -*- coding: utf-8 -*-

"""
In this program, we evaluate a PH/PH/C queue, where the inter-arrival and service time distributions
reduce to exponential distributions. We validate the output by computing the difference from the results of the
corresponding M/M/C queue.
"""

#--------------------------------
#   PREAMPLE
#--------------------------------

import os
import io
import math
import sys
import contextlib
import numpy as np

#Load phph from the src-folder so the test can be run without installing
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
)

import phph

#--------------------------------
#   M/M/C FUNCTIONS 
#--------------------------------

def probEmptyMMC(arrivalRate,serviceRate,servers):
    #probability that the M/M/C queue is empty
    rho = arrivalRate/(serviceRate*servers)
    pr=0
    for n in range(servers):
        pr+=math.pow(servers*rho,n)/math.factorial(n)
    pr+=(math.pow(servers*rho,servers)/math.factorial(servers))*(1/(1-rho))    
    return 1/pr

def probNOccupied(arrivalRate,serviceRate,servers,n):
    #probability of n customers in the M/M/c queue
    rho = arrivalRate/(serviceRate*servers)
    if n<servers:
        pr = (math.pow(rho*servers,n)/math.factorial(n))*probEmptyMMC(arrivalRate,serviceRate,servers)
    else:
        pr = ((math.pow(rho,n)*math.pow(servers,servers))/math.factorial(servers))*probEmptyMMC(arrivalRate,serviceRate,servers)
    return pr

def meanWaitingTimeMMC(arrivalRate,serviceRate,servers):
    #expected waiting time in the M/M/c queue
    wait = (math.pow(arrivalRate/serviceRate,servers)*serviceRate)/( math.factorial(servers-1)*math.pow(servers*serviceRate-arrivalRate,2))
    wait *= probEmptyMMC(arrivalRate,serviceRate,servers)
    return wait

def meanOccupancyMMC(arrivalRate,serviceRate,servers):
    #expected occupancy of the M/M/c queue
    return arrivalRate*(meanWaitingTimeMMC(arrivalRate,serviceRate,servers)+(1/serviceRate))

def waitMomentMMC(arrivalRate,serviceRate,servers,k):
    #k'th moment of the waiting time in the M/M/c queue (the waiting time is zero,
    #or else exponential with rate servers*serviceRate-arrivalRate)
    rate = servers*serviceRate-arrivalRate
    return waitDistMMC(arrivalRate,serviceRate,servers,0)*math.factorial(k)/math.pow(rate,k)

def waitMGFMMC(arrivalRate,serviceRate,servers,s):
    #moment generating function of the waiting time in the M/M/c queue, for s
    #below servers*serviceRate-arrivalRate
    rate = servers*serviceRate-arrivalRate
    probWait = waitDistMMC(arrivalRate,serviceRate,servers,0)
    return 1-probWait+probWait*rate/(rate-s)

def waitDistMMC(arrivalRate,serviceRate,servers,t):
    #probability that an arriving customer has to wait
    #more than t units of time
    rho = arrivalRate/(serviceRate*servers)
    pr=0
    for n in range(servers):
        pr+=probNOccupied(arrivalRate,serviceRate,servers,n)
    pr += probEmptyMMC(arrivalRate,serviceRate,servers)*((math.pow(servers,servers)*math.pow(rho,servers))/math.factorial(servers))*((math.exp(-serviceRate*servers*(1-rho)*t)-1)/(rho-1))    
    return 1-pr

#--------------------------------
#   PH/PH/C QUEUE 
#--------------------------------

#Server capacity
servers = 5

#Arrival parameters

#Initial distribution
arrivalInitDistribution = np.array([[(1/6),(1/3),(1/2)]])

#Phase-type generator
arrivalGenerator = np.array([[-13,4,6],
                             [13,-19,3],
                             [3,1,-7]])

#Service parameters

#Initial distribution
serviceInitDistribution = np.array([[(5/9),(1/3),(1/9)]])

#Phase-type generator
serviceGenerator = np.array([[-3,1,1],
                             [9,-15,5],
                             [11,4,-16]])


#Create the model
mdl = phph.model(arrivalInitDistribution,arrivalGenerator,
                 serviceInitDistribution,serviceGenerator,
                 servers)

#--------------------------------
#   VALIDATION 
#--------------------------------

#Expected waiting time, E[W], difference
diffExpected = abs(mdl.meanWaitingTime()-meanWaitingTimeMMC(3,1,servers))
print(diffExpected)

#Expected number of customers in system, E[C], difference
diffOccupancy = abs(mdl.meanOccupancy()-meanOccupancyMMC(3,1,servers))
print(diffOccupancy)

#Probability that the system is empty, P(C=0), difference
diffProbEmpty = abs(mdl.probEmpty()-probEmptyMMC(3,1,servers))
print(diffProbEmpty)

#E[W], E[W]+E[S], E[C] and E[Q] difference for both types (observed by the
#customers and by Poisson arrivals, equal when the arrivals are Poisson), largest
diffMeanTypes = []
for meanType in ("actual","virtual"):
    diffMeanTypes.append(abs(mdl.meanWaitingTime(type=meanType)-meanWaitingTimeMMC(3,1,servers)))
    diffMeanTypes.append(abs(mdl.meanResponse(type=meanType)-(meanWaitingTimeMMC(3,1,servers)+1)))
    diffMeanTypes.append(abs(mdl.meanOccupancy(type=meanType)-meanOccupancyMMC(3,1,servers)))
    diffMeanTypes.append(abs(mdl.meanQueueLength(type=meanType)-3*meanWaitingTimeMMC(3,1,servers)))
print(np.max(diffMeanTypes))

#Parameters of the waiting time distribution before waitDist has been called,
#which waitDistParameters must derive itself, without printing anything
output = io.StringIO()
with contextlib.redirect_stdout(output):
    parametersBefore = mdl.waitDistParameters()
missingParameters = parametersBefore is None or output.getvalue() != ""

#Probability of waiting longer than t=1 time units, P(W>t), difference
diffWait = abs(mdl.waitDist(1)-waitDistMMC(3,1,servers,1))
print(diffWait)

#P(W>t) difference for each method of waitDist and both types (the actual
#and virtual waiting times are equal when the arrivals are Poisson), largest
diffWaitMethods = []
for method in ("asmussen","ramaswami","brute"):
    for waitType in ("actual","virtual"):
        diffWaitMethods.append(abs(mdl.waitDist(1,type=waitType,method=method)-waitDistMMC(3,1,servers,1)))
print(np.max(diffWaitMethods))

#E[W^k] for k up to 4, E[W], Var[W] and E[exp(sW)] at s=-1, 1 and 1.5 (below the
#decay rate of 2) difference for each method and both types, largest
diffWaitMoments = []
for waitType in ("actual","virtual"):
    diffWaitMoments.append(abs(mdl.meanWaitingTime(type=waitType,method="little")-meanWaitingTimeMMC(3,1,servers)))
for method in ("asmussen","ramaswami"):
    for waitType in ("actual","virtual"):
        for k in range(1,5):
            diffWaitMoments.append(abs(mdl.waitMoment(k,type=waitType,method=method)-waitMomentMMC(3,1,servers,k)))
        diffWaitMoments.append(abs(mdl.meanWaitingTime(type=waitType,method=method)-meanWaitingTimeMMC(3,1,servers)))
        diffWaitMoments.append(abs(mdl.varWaitingTime(type=waitType,method=method)-(waitMomentMMC(3,1,servers,2)-waitMomentMMC(3,1,servers,1)**2)))
        for s in (-1,1,1.5):
            diffWaitMoments.append(abs(mdl.waitMGF(s,type=waitType,method=method)-waitMGFMMC(3,1,servers,s)))
print(np.max(diffWaitMoments))

#E[exp(sW)] close to the decay rate, at s=1.98, where the series of ramaswami needs
#about 90,000 terms and is rescaled, relative difference for both methods and both
#types, largest
diffMGFDecay = []
for method in ("asmussen","ramaswami"):
    for waitType in ("actual","virtual"):
        diffMGFDecay.append(abs(mdl.waitMGF(1.98,type=waitType,method=method)/waitMGFMMC(3,1,servers,1.98)-1))
print(np.max(diffMGFDecay))

#Parameters of the waiting time distribution, P(W>0) and E[W] difference, largest
initDist, phGen = mdl.waitDistParameters()
diffParameters = np.max([abs(np.sum(initDist)-waitDistMMC(3,1,servers,0)),
                         abs(-np.sum(np.matmul(initDist,np.linalg.inv(phGen)))-meanWaitingTimeMMC(3,1,servers))])
print(diffParameters)

#The parameters must be the same whether waitDistParameters or waitDist derives
#them, largest difference
mdlWaitFirst = phph.model(arrivalInitDistribution,arrivalGenerator,
                          serviceInitDistribution,serviceGenerator,
                          servers)
mdlWaitFirst.waitDist(1)
initDistFirst, phGenFirst = mdlWaitFirst.waitDistParameters()
if missingParameters:
    diffParameterOrder = float("nan")
else:
    diffParameterOrder = np.max([np.max(np.abs(initDistFirst-parametersBefore[0])),
                                 np.max(np.abs(phGenFirst-parametersBefore[1]))])
print(diffParameterOrder)

#P(K=k) difference for both types and k up to 2*servers+4 (the distributions
#observed by the customers and by Poisson arrivals are equal when the arrivals are
#Poisson), largest
diffProbK = []
for k in range(2*servers+5):
    for kType in ("actual","virtual"):
        diffProbK.append(abs(mdl.probK(k,type=kType)-probNOccupied(3,1,servers,k)))
print(np.max(diffProbK))

#The same queue with an extra arrival phase that is never visited (initial
#probability zero and no transitions into it). P(K=k), P(W>0) and P(W>t) for each
#method of waitDist, largest difference
arrivalInitUnvisited = np.array([[0,(1/6),(1/3),(1/2)]])
arrivalGeneratorUnvisited = np.array([[-3,0,0,0],
                                      [0,-13,4,6],
                                      [0,13,-19,3],
                                      [0,3,1,-7]])
mdlUnvisited = phph.model(arrivalInitUnvisited,arrivalGeneratorUnvisited,
                          serviceInitDistribution,serviceGenerator,
                          servers)
diffUnvisited = [abs(mdlUnvisited.probK(k)-probNOccupied(3,1,servers,k)) for k in range(2*servers+5)]
diffUnvisited.append(abs(mdlUnvisited.probWait()-waitDistMMC(3,1,servers,0)))
for method in ("asmussen","ramaswami","brute"):
    diffUnvisited.append(abs(mdlUnvisited.waitDist(1,method=method)-waitDistMMC(3,1,servers,1)))
print(np.max(diffUnvisited))

#E[W], E[C], P(C=0) and P(W>t), largest difference for each combination of the methods
#deriving Neuts' matrix and the boundary probabilities
diffSolvers = []
for neutsMethod in ("logred","stewart"):
    for boundaryMethod in ("rk","gauss","power"):
        mdlSolver = phph.model(arrivalInitDistribution,arrivalGenerator,
                               serviceInitDistribution,serviceGenerator,
                               servers,neutsMethod=neutsMethod,boundaryMethod=boundaryMethod)
        diffSolvers.append(abs(mdlSolver.meanWaitingTime()-meanWaitingTimeMMC(3,1,servers)))
        diffSolvers.append(abs(mdlSolver.meanOccupancy()-meanOccupancyMMC(3,1,servers)))
        diffSolvers.append(abs(mdlSolver.probEmpty()-probEmptyMMC(3,1,servers)))
        diffSolvers.append(abs(mdlSolver.waitDist(1)-waitDistMMC(3,1,servers,1)))
print(np.max(diffSolvers))

#The brute method of waitDist must follow eps: P(W>t) of the brute and asmussen
#methods for both types with eps=1e-12, largest difference
mdlEps = phph.model(arrivalInitDistribution,arrivalGenerator,
                    serviceInitDistribution,serviceGenerator,
                    servers,eps=1e-12)
diffBruteEps = np.max([abs(mdlEps.waitDist(t,type=waitType,method="brute")-mdlEps.waitDist(t,type=waitType))
                       for t in (0.1,1,3) for waitType in ("actual","virtual")])
print(diffBruteEps)

#The parameters can also be given as NumPy matrices, lists, 1-D arrays or columns,
#and the number of servers as a whole float or a NumPy integer, with the same
#results, largest difference
inputForms = ((np.matrix,np.matrix,float(servers)),
              (lambda x: x.tolist(),lambda x: x.tolist(),np.int64(servers)),
              (np.ravel,np.asarray,servers),
              (np.transpose,np.asarray,servers))
diffInputs = []
for vectorForm, matrixForm, serversForm in inputForms:
    mdlInput = phph.model(vectorForm(arrivalInitDistribution),matrixForm(arrivalGenerator),
                          vectorForm(serviceInitDistribution),matrixForm(serviceGenerator),
                          serversForm)
    diffInputs.append(abs(mdlInput.meanWaitingTime()-mdl.meanWaitingTime()))
    diffInputs.append(abs(mdlInput.waitDist(1)-mdl.waitDist(1)))
    diffInputs.append(abs(mdlInput.probK(servers+1)-mdl.probK(servers+1)))
print(np.max(diffInputs))

#Invalid parameters and options must raise an exception of the right type,
#without printing anything
def raisesError(exception, function):
    #True if function() raises the exception and prints nothing (NumPy's warnings
    #of overflow, when the tolerance cannot be reached, are silenced)
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output), np.errstate(all="ignore"):
            function()
    except exception:
        return output.getvalue() == ""
    except Exception:
        return False
    return False

def runsQuietly(function):
    #True if function() raises nothing and prints nothing
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            function()
    except Exception:
        return False
    return output.getvalue() == ""

#The model must accept phase-type distributions of the inter-arrival time, also
#when their sums are off by rounding (0.1+0.2+0.7 and -0.6+0.2+0.4), and reject the
#rest with a ValueError
feasibleCases = (
    (True,[0.1,0.2,0.7],[[-0.6,0.2,0.4],[0,-1,0],[0,0,-1]]),
    (True,[[0,1]],[[-1,1],[0,-2]]),
    (False,[0.5,0.4],[[-1,0],[0,-1]]),
    (False,[0.7,0.4],[[-1,0],[0,-1]]),
    (False,[0,0],[[-1,0],[0,-1]]),
    (False,[1.2,-0.2],[[-1,0],[0,-1]]),
    (False,[1,0],[[1,0],[0,-1]]),
    (False,[1,0],[[-1,-1],[0,-1]]),
    (False,[1,0],[[-1,2],[0,-1]]),
    (False,[1,0,0],[[-2,1,0],[0,-1,1],[0,1,-1]]),
    (False,[1,0,0],[[-1,0],[0,-1]]),
    (False,[1,0],[[-1,0,0],[0,-1,0]]),
    (False,[1,np.nan],[[-1,0],[0,-1]]),
    (False,"one",[[-1]]),
)
wrongFeasible = []
for k, (feasible, dist, gen) in enumerate(feasibleCases):
    function = lambda: phph.model(dist,gen,serviceInitDistribution,serviceGenerator,servers)
    if (feasible and not runsQuietly(function)) or (not feasible and not raisesError(ValueError,function)):
        wrongFeasible.append(k)
print(wrongFeasible)

#The other invalid parameters and options
parameters = (arrivalInitDistribution,arrivalGenerator,serviceInitDistribution,serviceGenerator)
mdlErrors = phph.model(*parameters,servers)
errorCases = (
    #options of the model
    (ValueError, lambda: phph.model(*parameters,servers,neutsMethod="unknown")),
    (ValueError, lambda: phph.model(*parameters,servers,boundaryMethod="unknown")),
    (ValueError, lambda: phph.model(*parameters,servers,eps=0)),
    (TypeError, lambda: phph.model(*parameters,servers,eps="1e-9")),
    #number of servers, and an unstable queue (load 3/2)
    (ValueError, lambda: phph.model(*parameters,0)),
    (ValueError, lambda: phph.model(*parameters,2.5)),
    (TypeError, lambda: phph.model(*parameters,"5")),
    (ValueError, lambda: phph.model(*parameters,2)),
    #parameters that are not a phase-type distribution
    (ValueError, lambda: phph.model(arrivalInitDistribution[:,:2],*parameters[1:],servers)),
    (ValueError, lambda: phph.model(arrivalInitDistribution*0.9,*parameters[1:],servers)),
    (ValueError, lambda: phph.model(arrivalInitDistribution*1.1,*parameters[1:],servers)),
    (ValueError, lambda: phph.model(arrivalInitDistribution,arrivalGenerator[:,:2],*parameters[2:],servers)),
    (ValueError, lambda: phph.model(*parameters[:3],-serviceGenerator,servers)),
    (ValueError, lambda: phph.model("one",*parameters[1:],servers)),
    #Neuts' matrix cannot converge to a tolerance below the rounding error
    (RuntimeError, lambda: phph.model(*parameters,servers,eps=1e-30)),
    #arguments of the metrics
    (ValueError, lambda: mdlErrors.waitDist(1,method="unknown")),
    (ValueError, lambda: mdlErrors.waitDist(1,type="unknown")),
    (ValueError, lambda: mdlErrors.waitDist(-1)),
    (ValueError, lambda: mdlErrors.waitDist(float("nan"))),
    (TypeError, lambda: mdlErrors.waitDist("1")),
    (ValueError, lambda: mdlErrors.waitDistParameters(type="unknown")),
    (ValueError, lambda: mdlErrors.meanWaitingTime(type="unknown")),
    (ValueError, lambda: mdlErrors.meanWaitingTime(method="unknown")),
    (ValueError, lambda: mdlErrors.varWaitingTime(type="unknown")),
    (ValueError, lambda: mdlErrors.varWaitingTime(method="brute")),
    (ValueError, lambda: mdlErrors.waitMoment(0)),
    (ValueError, lambda: mdlErrors.waitMoment(1.5)),
    (TypeError, lambda: mdlErrors.waitMoment("1")),
    (ValueError, lambda: mdlErrors.waitMoment(1,type="unknown")),
    (ValueError, lambda: mdlErrors.waitMoment(1,method="unknown")),
    (ValueError, lambda: mdlErrors.waitMGF(2.5)),
    (ValueError, lambda: mdlErrors.waitMGF(2.5,method="ramaswami")),
    (ValueError, lambda: mdlErrors.waitMGF(float("inf"))),
    (TypeError, lambda: mdlErrors.waitMGF("1")),
    (ValueError, lambda: mdlErrors.waitMGF(1,type="unknown")),
    (ValueError, lambda: mdlErrors.waitMGF(1,method="unknown")),
    (ValueError, lambda: mdlErrors.meanResponse(type="unknown")),
    (ValueError, lambda: mdlErrors.meanOccupancy(type="unknown")),
    (ValueError, lambda: mdlErrors.meanQueueLength(type="unknown")),
    (ValueError, lambda: mdlErrors.probWait(type="unknown")),
    (ValueError, lambda: mdlErrors.probEmpty(type="unknown")),
    (ValueError, lambda: mdlErrors.probK(1,type="unknown")),
    (ValueError, lambda: mdlErrors.probK(-1)),
    (ValueError, lambda: mdlErrors.probK(1.5)),
    (ValueError, lambda: mdlErrors.localStateDist(-1)),
    #the series of ramaswami and the levels of brute are capped (private methods,
    #called with a cap too small for the tolerance)
    (RuntimeError, lambda: mdlErrors._model__ramaswamiWaitDist(1,"actual",maxTerms=5)),
    (RuntimeError, lambda: mdlErrors._model__ramaswamiSum("actual",2,1.0,maxTerms=5)),
    (RuntimeError, lambda: mdlErrors._model__actualWaitDist(1,maxLevels=5)),
    (RuntimeError, lambda: mdlErrors._model__virtualWaitDist(1,maxLevels=5)),
)
missingErrors = [k for k, (exception, function) in enumerate(errorCases) if not raisesError(exception,function)]
print(missingErrors)

if np.round(diffExpected,9)!=0.0 or np.round(diffOccupancy,9)!=0.0 or np.round(diffProbEmpty,9)!=0.0 or np.round(diffWait,9)!=0.0 or np.round(np.max(diffMeanTypes),9)!=0.0 or np.round(np.max(diffWaitMethods),9)!=0.0 or np.round(np.max(diffWaitMoments),9)!=0.0 or np.round(np.max(diffMGFDecay),9)!=0.0 or np.round(diffParameters,9)!=0.0 or np.round(np.max(diffProbK),9)!=0.0 or np.round(np.max(diffUnvisited),9)!=0.0 or np.round(np.max(diffSolvers),9)!=0.0 or np.round(diffParameterOrder,9)!=0.0 or np.round(np.max(diffInputs),9)!=0.0 or not diffBruteEps<=1e-12 or missingParameters or wrongFeasible or missingErrors:
    sys.exit("Validation test failed. The metrics could not be replicated.")
else:
    print("queue_test passed!")
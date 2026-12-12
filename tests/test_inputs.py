# -*- coding: utf-8 -*-

"""
In this program, we check the inputs of phph. The parameters of a PH/PH/C queue can be given
in several forms, which must all give the same results, and invalid parameters and options must
raise an exception of the right type without printing anything.
"""

#--------------------------------
#   PREAMPLE
#--------------------------------

import os
import io
import sys
import contextlib
import numpy as np

#Load phph from the src-folder so the test can be run without installing
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
)

import phph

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

if np.round(np.max(diffInputs),9)!=0.0 or wrongFeasible or missingErrors:
    sys.exit("Validation test failed. The inputs were not handled as expected.")
else:
    print("test_inputs passed!")

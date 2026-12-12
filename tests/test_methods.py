# -*- coding: utf-8 -*-

"""
In this program, we evaluate ten PH/PH/C queues and check that the methods of phph agree with
each other. The three methods of waitdist must agree, and so must the methods deriving Neuts' matrix
and the boundary probabilities. The parameters of the waiting time distribution must define a phase-type
distribution with the probability of waiting and the mean waiting time, and the methods asmussen and
ramaswami must agree on the moments and the moment generating function of the waiting time. The results
must not depend on the order in which the methods are called, and the method brute of waitdist must
follow the tolerance eps of the model.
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
#   PARAMETERS
#--------------------------------

#Tolerance for comparisons that are exact in theory
tol = 1e-12

#Largest relative difference allowed between the parameters of the waiting time
#distribution and probwait and meanwaitingtime (largest measured 4.2e-10 for the sum
#of the initial distribution and 5.5e-10 for the mean)
parameterTol = 1e-8

#Points at which waitdist is compared between its methods and between the methods
#deriving Neuts' matrix and the boundary probabilities, in units of E[W|W>0]
waitPointMultiples = np.array([0.0, 0.1, 0.25, 0.5, 0.8, 1.2, 1.8, 2.7])

#Largest difference allowed between the methods of waitdist (brute and ramaswami
#leave out probability below a tenth of the model's eps of 1e-9)
waitMethods = ("asmussen", "ramaswami", "brute")
methodTol = 1e-8

#Tolerance of the model when checking that the method brute of waitdist follows eps,
#and the largest difference allowed between brute and asmussen at that tolerance
bruteEps = 1e-12
bruteTol = 1e-12

#Moments of the waiting time and points of its moment generating function (as
#fractions of the decay rate, and as negative multiples of 1/E[W|W>0]) compared
#between the methods asmussen and ramaswami, relative to methodTol (largest
#difference measured 1.7e-9 for E[W^4] and 1.0e-9 for the MGF at 3/4 of the decay
#rate)
momentOrders = (1, 2, 3)
mgfFractions = (0.25, 0.5, 0.75)
mgfMultiples = (-0.5, -2.0)

#Combinations of the methods deriving Neuts' matrix and the boundary probabilities,
#compared with the default (logred, rk), and the largest relative difference allowed.
#stewart stops when the residual A0 + R A1 + R^2 A2 is below the model's eps, which
#leaves a larger error in Neuts' matrix than logred (largest difference measured
#2.0e-8; 4.2e-10 for gauss and for power)
solverMethods = (("logred", "gauss"), ("logred", "power"), ("stewart", "rk"), ("stewart", "gauss"))
solverTol = 1e-7


#--------------------------------
#   PH/PH/C QUEUES
#--------------------------------

#Each queue: label, arrival initial distribution and generator (before scaling),
#service initial distribution and generator, servers, and load lambda*E[S]/C
queues = (
    ("E2/H2/1",
     np.array([1.0, 0.0]), np.array([[-2.0, 2.0], [0.0, -2.0]]),
     np.array([0.3, 0.7]), np.array([[-0.5, 0.0], [0.0, -3.0]]),
     1, 0.6),
    ("M/E3/2",
     np.array([1.0]), np.array([[-1.0]]),
     np.array([1.0, 0.0, 0.0]), np.array([[-3.0, 3.0, 0.0], [0.0, -3.0, 3.0], [0.0, 0.0, -3.0]]),
     2, 0.75),
    ("H2/M/3",
     np.array([0.2, 0.8]), np.array([[-0.4, 0.0], [0.0, -5.0]]),
     np.array([1.0]), np.array([[-1.0]]),
     3, 0.7),
    ("C3/C2/2",
     np.array([1.0, 0.0, 0.0]), np.array([[-3.0, 2.0, 0.0], [0.0, -4.0, 1.5], [0.0, 0.0, -2.5]]),
     np.array([1.0, 0.0]), np.array([[-1.5, 0.6], [0.0, -0.8]]),
     2, 0.8),
    ("G3/H2/4",
     np.array([1/6, 1/3, 1/2]), np.array([[-13.0, 4.0, 6.0], [13.0, -19.0, 3.0], [3.0, 1.0, -7.0]]),
     np.array([0.25, 0.75]), np.array([[-0.4, 0.0], [0.0, -2.2]]),
     4, 0.75),
    ("E2/E2/5",
     np.array([1.0, 0.0]), np.array([[-2.0, 2.0], [0.0, -2.0]]),
     np.array([1.0, 0.0]), np.array([[-1.6, 1.6], [0.0, -2.4]]),
     5, 0.85),
    ("H2/H2/3",
     np.array([0.3, 0.7]), np.array([[-0.5, 0.0], [0.0, -3.0]]),
     np.array([0.35, 0.65]), np.array([[-0.6, 0.0], [0.0, -2.0]]),
     3, 0.7),
    ("M/H2/6",
     np.array([1.0]), np.array([[-1.0]]),
     np.array([0.4, 0.6]), np.array([[-0.45, 0.0], [0.0, -3.5]]),
     6, 0.7),
    ("G2/G3/2",
     np.array([0.6, 0.4]), np.array([[-3.0, 1.0], [2.5, -4.0]]),
     np.array([0.5, 0.3, 0.2]), np.array([[-3.0, 1.0, 1.0], [2.0, -5.0, 1.5], [0.5, 1.0, -2.0]]),
     2, 0.65),
    ("E4/C2/6",
     np.array([1.0, 0.0, 0.0, 0.0]), np.array([[-4.0, 4.0, 0.0, 0.0], [0.0, -4.0, 4.0, 0.0], [0.0, 0.0, -4.0, 4.0], [0.0, 0.0, 0.0, -4.0]]),
     np.array([0.7, 0.3]), np.array([[-2.0, 0.9], [0.0, -0.7]]),
     6, 0.65),
)

#Means compared between the methods deriving Neuts' matrix and the boundary probabilities
means = ("meanwaitingtime actual", "meanwaitingtime virtual", "meanresponse actual", "meanresponse virtual",
         "meanoccupancy actual", "meanoccupancy virtual", "meanqueuelength actual", "meanqueuelength virtual")

#--------------------------------
#   FUNCTIONS
#--------------------------------

def isFeasible(initDist, phGen):
    #checks that (initdist, phGen) is a phase-type distribution
    if initDist.ndim != 1 or phGen.shape != (initDist.size, initDist.size):
        return False
    if np.any(initDist < 0.0) or abs(np.sum(initDist) - 1.0) > tol:
        return False
    offDiagonal = phGen - np.diag(np.diag(phGen))
    if np.any(np.diag(phGen) >= 0.0) or np.any(offDiagonal < 0.0):
        return False
    return bool(np.all(np.sum(phGen, axis=1) <= tol))

def phMean(initDist, phGen):
    #mean of the phase-type distribution
    return float(-initDist @ np.linalg.solve(phGen, np.ones(initDist.size)))

def scalar(value):
    #a metric of phph as a float
    return float(np.ravel(value)[0])

def metric(case, label, name, function, *args, **kwargs):
    #calls a method of the model and fails the test if it raises or returns a non-finite value
    try:
        value = scalar(function(*args, **kwargs))
    except Exception as error:
        sys.exit("Validation test failed. Queue %d (%s): %s raised %s: %s" % (case, label, name, type(error).__name__, error))
    if not np.isfinite(value):
        sys.exit("Validation test failed. Queue %d (%s): %s returned %r." % (case, label, name, value))
    return value

def newModel(case, label, *args, **kwargs):
    #creates a model and fails the test if phph.model raises
    try:
        return phph.model(*args, **kwargs)
    except Exception as error:
        options = ", ".join("%s=%r" % (key, value) for key, value in kwargs.items())
        sys.exit("Validation test failed. Queue %d (%s): phph.model(%s) raised %s: %s" % (case, label, options, type(error).__name__, error))

def solverMetrics(case, label, mdl, servers, points):
    #the means, the probabilities, waitdist at the points and probk up to twice the
    #number of servers, compared between the methods deriving Neuts' matrix and the
    #boundary probabilities
    values = [metric(case, label, "%s(type='%s')" % tuple(name.split()), getattr(mdl, name.split()[0]), type=name.split()[1]) for name in means]
    for name in ("probwait", "probempty"):
        for kind in ("actual", "virtual"):
            values.append(metric(case, label, "%s(type='%s')" % (name, kind), getattr(mdl, name), type=kind))
    for kind in ("actual", "virtual"):
        values += [metric(case, label, "waitdist(%g, type='%s')" % (point, kind), mdl.waitdist, point, type=kind) for point in points]
        values += [metric(case, label, "probk(%d, type='%s')" % (k, kind), mdl.probk, k, type=kind) for k in range(2 * servers)]
    return np.array(values)

#--------------------------------
#   VALIDATION
#--------------------------------

for case, (label, arrInit, arrGen, serInit, serGen, servers, load) in enumerate(queues, start=1):

    if not isFeasible(arrInit, arrGen) or not isFeasible(serInit, serGen) or not 0.0 < load < 1.0:
        sys.exit("Validation test failed. Queue %d (%s) has infeasible parameters." % (case, label))

    #Scale the arrivals to the load of the queue
    arrivalRate = load * servers / phMean(serInit, serGen)
    arrGen = arrGen * arrivalRate * phMean(arrInit, arrGen)

    #Create the model
    mdl = newModel(case, label, arrInit, arrGen, serInit, serGen, servers)

    theory = {}
    for waitType in ("actual", "virtual"):
        theory["probwait %s" % waitType] = metric(case, label, "probwait(type='%s')" % waitType, mdl.probwait, type=waitType)
        theory["meanwaitingtime %s" % waitType] = metric(case, label, "meanwaitingtime(type='%s')" % waitType, mdl.meanwaitingtime, type=waitType)

    #The distribution observed by the customers must sum to one, P(K<C) + P(W>0) = 1
    total = sum(metric(case, label, "probk(%d, type='actual')" % k, mdl.probk, k, type="actual") for k in range(servers)) + theory["probwait actual"]
    if not abs(total - 1.0) <= tol:
        sys.exit("Validation test failed. Queue %d (%s): P(K<C) + P(W>0) observed by the customers is %.15g, not one." % (case, label, total))

    #The parameters of the waiting time distribution must define a phase-type distribution
    #whose initial distribution sums to probwait and whose mean is meanwaitingtime
    for waitType in ("actual", "virtual"):
        try:
            initDist, phGen = mdl.waitdistparameters(type=waitType)
        except Exception as error:
            sys.exit("Validation test failed. Queue %d (%s): waitdistparameters(type='%s') raised %s: %s" % (case, label, waitType, type(error).__name__, error))
        initDist = np.ravel(initDist)
        if not isFeasible(initDist / np.sum(initDist), phGen):
            sys.exit("Validation test failed. Queue %d (%s): waitdistparameters(type='%s') is not a phase-type distribution." % (case, label, waitType))
        expected = theory["probwait %s" % waitType]
        if not abs(np.sum(initDist) - expected) <= parameterTol * expected:
            sys.exit("Validation test failed. Queue %d (%s): the initial distribution of waitdistparameters(type='%s') sums to %.15g, not probwait %.15g." % (case, label, waitType, np.sum(initDist), expected))
        expected = theory["meanwaitingtime %s" % waitType]
        if not abs(phMean(initDist, phGen) - expected) <= parameterTol * expected:
            sys.exit("Validation test failed. Queue %d (%s): the mean of waitdistparameters(type='%s') is %.15g, not meanwaitingtime %.15g." % (case, label, waitType, phMean(initDist, phGen), expected))

    #waitdistparameters must also work when it is the first method called on a new
    #model, before waitdist has derived the parameters, and print nothing. The
    #parameters must be the same as when waitdist derives them first
    for waitType in ("actual", "virtual"):
        mdlParametersFirst = newModel(case, label, arrInit, arrGen, serInit, serGen, servers)
        output = io.StringIO()
        try:
            with contextlib.redirect_stdout(output):
                parametersFirst = mdlParametersFirst.waitdistparameters(type=waitType)
        except Exception as error:
            sys.exit("Validation test failed. Queue %d (%s): waitdistparameters(type='%s') on a new model raised %s: %s" % (case, label, waitType, type(error).__name__, error))
        if output.getvalue() != "":
            sys.exit("Validation test failed. Queue %d (%s): waitdistparameters(type='%s') on a new model printed %r." % (case, label, waitType, output.getvalue()))
        mdlWaitFirst = newModel(case, label, arrInit, arrGen, serInit, serGen, servers)
        metric(case, label, "waitdist(1, type='%s')" % waitType, mdlWaitFirst.waitdist, 1.0, type=waitType)
        parametersAfter = mdlWaitFirst.waitdistparameters(type=waitType)
        if parametersFirst is None or any(np.shape(first) != np.shape(after) or np.any(np.asarray(first) != np.asarray(after)) for first, after in zip(parametersFirst, parametersAfter)):
            sys.exit("Validation test failed. Queue %d (%s): waitdistparameters(type='%s') differs between a new model and one where waitdist has derived the parameters." % (case, label, waitType))

    #The moments, the variance and the moment generating function of the waiting time
    #must agree between the methods asmussen and ramaswami. The decay rate of the
    #waiting time is -max Re(eig(G)), where G is its generator
    decayRate = -np.max(np.linalg.eigvals(mdl.waitdistparameters()[1]).real)
    for waitType in ("actual", "virtual"):
        conditional = theory["meanwaitingtime %s" % waitType] / theory["probwait %s" % waitType]
        calls = [("waitmoment(%d, type='%s'" % (k, waitType), mdl.waitmoment, (k,)) for k in momentOrders]
        calls += [("meanwaitingtime(type='%s'" % waitType, mdl.meanwaitingtime, ()),
                  ("varwaitingtime(type='%s'" % waitType, mdl.varwaitingtime, ())]
        calls += [("waitmgf(%.6g, type='%s'" % (point, waitType), mdl.waitmgf, (point,))
                  for point in [fraction * decayRate for fraction in mgfFractions] + [multiple / conditional for multiple in mgfMultiples]]
        for name, function, args in calls:
            values = [metric(case, label, "%s, method='%s')" % (name, method), function, *args, type=waitType, method=method) for method in ("asmussen", "ramaswami")]
            if not abs(values[1] - values[0]) <= methodTol * abs(values[0]):
                sys.exit("Validation test failed. Queue %d (%s): %s) differs by %.3g (relative) between methods 'asmussen' and 'ramaswami'." % (case, label, name, abs(values[1] - values[0]) / abs(values[0])))

    #Each of these methods must also work when it is the first one called on a new model,
    #before waitdist or waitdistparameters has derived anything, and print nothing. It
    #must give the same value as on the model above after waitdist, and so must waitdist
    #called afterwards on the new model, at E[W] and far in the tail, at 20 E[W|W>0]
    waitPoints = (theory["meanwaitingtime actual"], 20.0 * theory["meanwaitingtime actual"] / theory["probwait actual"])
    for method in ("asmussen", "ramaswami"):
        for waitType in ("actual", "virtual"):
            for name, args in (("meanwaitingtime", ()), ("varwaitingtime", ()), ("waitmoment", (3,)), ("waitmgf", (0.5 * decayRate,))):
                call = "%s(%stype='%s', method='%s')" % (name, "".join("%.6g, " % arg for arg in args), waitType, method)
                mdlFirst = newModel(case, label, arrInit, arrGen, serInit, serGen, servers)
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    first = metric(case, label, call, getattr(mdlFirst, name), *args, type=waitType, method=method)
                    firstWait = [metric(case, label, "waitdist(%.6g) after %s" % (waitPoint, call), mdlFirst.waitdist, waitPoint, type=waitType, method=method) for waitPoint in waitPoints]
                if output.getvalue() != "":
                    sys.exit("Validation test failed. Queue %d (%s): %s on a new model printed %r." % (case, label, call, output.getvalue()))
                waitValue = [metric(case, label, "waitdist(%.6g, type='%s', method='%s')" % (waitPoint, waitType, method), mdl.waitdist, waitPoint, type=waitType, method=method) for waitPoint in waitPoints]
                if first != metric(case, label, call, getattr(mdl, name), *args, type=waitType, method=method) or firstWait != waitValue:
                    sys.exit("Validation test failed. Queue %d (%s): %s, or waitdist after it, gives a different value when it is the first method called on a new model." % (case, label, call))

    #The methods of waitdist must agree at the points
    conditionalMean = theory["meanwaitingtime actual"] / theory["probwait actual"]
    points = waitPointMultiples * conditionalMean
    for waitType in ("actual", "virtual"):
        values = {}
        for method in waitMethods:
            values[method] = np.array([metric(case, label, "waitdist(%g, type='%s', method='%s')" % (point, waitType, method), mdl.waitdist, point, type=waitType, method=method) for point in points])
        for method in waitMethods[1:]:
            difference = np.max(np.abs(values[method] - values[waitMethods[0]]))
            if not difference <= methodTol:
                sys.exit("Validation test failed. Queue %d (%s): waitdist %s differs by %.3g between methods '%s' and '%s'." % (case, label, waitType, difference, waitMethods[0], method))
        #P(W>0) must equal probwait
        difference = abs(values[waitMethods[0]][0] - theory["probwait %s" % waitType])
        if not difference <= methodTol:
            sys.exit("Validation test failed. Queue %d (%s): waitdist(0, type='%s') differs by %.3g from probwait." % (case, label, waitType, difference))

    #The method brute of waitdist must follow eps: with a smaller eps of the model, it
    #must agree with asmussen to that tolerance
    mdlEps = newModel(case, label, arrInit, arrGen, serInit, serGen, servers, eps=bruteEps)
    for waitType in ("actual", "virtual"):
        difference = max(abs(metric(case, label, "waitdist(%g, type='%s', method='brute')" % (point, waitType), mdlEps.waitdist, point, type=waitType, method="brute")
                             - metric(case, label, "waitdist(%g, type='%s')" % (point, waitType), mdlEps.waitdist, point, type=waitType)) for point in points)
        if not difference <= bruteTol:
            sys.exit("Validation test failed. Queue %d (%s): with eps=%g, waitdist %s differs by %.3g between methods 'asmussen' and 'brute'." % (case, label, bruteEps, waitType, difference))

    #The methods deriving Neuts' matrix and the boundary probabilities must agree
    #with the default
    defaultValues = solverMetrics(case, label, mdl, servers, points)
    for neutsMethod, boundaryMethod in solverMethods:
        mdlSolver = newModel(case, label, arrInit, arrGen, serInit, serGen, servers, neutsmethod=neutsMethod, boundarymethod=boundaryMethod)
        difference = np.max(np.abs(solverMetrics(case, label, mdlSolver, servers, points) - defaultValues) / defaultValues)
        if not difference <= solverTol:
            sys.exit("Validation test failed. Queue %d (%s): the metrics differ by %.3g (relative) between the default methods and neutsmethod='%s', boundarymethod='%s'." % (case, label, difference, neutsMethod, boundaryMethod))

print("test_methods passed!")

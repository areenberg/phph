# -*- coding: utf-8 -*-

"""
In this program, we evaluate ten PH/PH/C queues and validate the output by comparing it
with a simulation of the same queues. Means and probabilities are compared using t-intervals,
and the distributions of the waiting time and the number of customers using chi-square tests.
The three methods of waitDist must also agree, and so must the methods deriving Neuts' matrix and
the boundary probabilities. The parameters of the waiting time distribution must define a phase-type
distribution with the probability of waiting and the mean waiting time, and the methods asmussen and
ramaswami must agree on the moments and the moment generating function of the waiting time, also when
they are the first methods called on a new model.
"""

#--------------------------------
#   PREAMPLE
#--------------------------------

import os
import io
import sys
import contextlib
import numpy as np
from scipy.stats import f, t

#Load phph from the src-folder so the test can be run without installing
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
)

import phph

#--------------------------------
#   PARAMETERS
#--------------------------------

#Seed of the random number generator
seed = 2

#Significance level shared by all checks (Bonferroni). Keeps the false-alarm rate below 1%
significance = 0.005

#Independent runs per queue
nRuns = 4000

#Customers before the observations start, and customers observed per run
nWarmup = 1500
nObserved = 500

#Fixed time points observed per run, spread between horizonStart and horizonEnd
#times the expected arrival time of customer nWarmup
nHorizons = 100
horizonStart = 0.5
horizonEnd = 0.8

#Start times kept per run (to count the waiting customers), and customers drawn at once
windowSize = 400
chunkSize = 100

#Bin edges of the positive waiting time, in units of E[W|W>0]
waitBinEdges = np.array([0.1, 0.25, 0.5, 0.8, 1.2, 1.8, 2.7])

#Smallest probability of a bin, and most bins for the number of customers
minBinProb = 0.02
maxBins = 15

#Tolerance for comparisons that are exact in theory
tol = 1e-12

#Largest relative difference allowed between the parameters of the waiting time
#distribution and probWait and meanWaitingTime (largest measured 4.2e-10 for the sum
#of the initial distribution and 5.5e-10 for the mean)
parameterTol = 1e-8

#Largest difference allowed between the methods of waitDist (brute and ramaswami
#leave out probability below a tenth of the model's eps of 1e-9)
waitMethods = ("asmussen", "ramaswami", "brute")
methodTol = 1e-8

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

#Checks per queue
means = ("meanWaitingTime actual", "meanWaitingTime virtual", "meanResponse actual", "meanResponse virtual",
         "meanOccupancy actual", "meanOccupancy virtual", "meanQueueLength actual", "meanQueueLength virtual")
secondMoments = ("waitMoment(2) actual", "waitMoment(2) virtual")
probabilities = ("probWait actual", "probWait virtual", "probEmpty actual", "probEmpty virtual")
distributions = ("waitDist actual", "waitDist virtual", "probK actual", "probK virtual")

#Confidence level of each check
nChecks = len(queues) * (len(means) + len(secondMoments) + len(probabilities) + len(distributions))
level = 1.0 - significance / nChecks

#--------------------------------
#   FUNCTIONS
#--------------------------------

def isFeasible(initDist, phGen):
    #checks that (initDist, phGen) is a phase-type distribution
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

def phSample(initDist, phGen, size, rng):
    #draws absorption times by running the underlying jump process
    #until absorption (independent of phph)
    nPhases = initDist.size
    totalRates = -np.diag(phGen)

    #jump probabilities, the last column being absorption
    jumps = np.zeros((nPhases, nPhases + 1))
    jumps[:, :nPhases] = phGen / totalRates[:, None]
    np.fill_diagonal(jumps[:, :nPhases], 0.0)
    jumps[:, nPhases] = -np.sum(phGen, axis=1) / totalRates
    cumJumps = np.cumsum(jumps, axis=1)
    cumJumps[:, -1] = 1.0
    cumInit = np.cumsum(initDist)
    cumInit[-1] = 1.0

    times = np.empty(size)
    index = np.arange(size)
    phase = np.searchsorted(cumInit, rng.random(size), side="right")
    elapsed = np.zeros(size)

    while index.size > 0:
        elapsed += rng.standard_exponential(index.size) / totalRates[phase]
        u = rng.random(index.size)
        rowCum = cumJumps[phase]
        nextPhase = np.zeros(index.size, dtype=int)
        for k in range(nPhases):
            nextPhase += u >= rowCum[:, k]
        absorbed = nextPhase == nPhases
        times[index[absorbed]] = elapsed[absorbed]
        index = index[~absorbed]
        phase = nextPhase[~absorbed]
        elapsed = elapsed[~absorbed]

    return times

def simulateQueue(arrInit, arrGen, serInit, serGen, servers, horizons, rng):
    #simulates nRuns independent FCFS PH/PH/C queues from empty, using the
    #Kiefer-Wolfowitz recursion on the times at which the servers become free.
    #Returns the waiting time, service time and number of customers seen by the
    #nObserved customers after nWarmup (actual), and the number of customers,
    #number waiting and virtual waiting time at the fixed times (virtual)
    nH = horizons.size
    rows = np.arange(nRuns)
    free = np.zeros((nRuns, servers))
    arrival = np.zeros(nRuns)
    starts = np.full((nRuns, windowSize), -np.inf)

    wait = np.zeros((nRuns, nObserved))
    service = np.zeros((nRuns, nObserved))
    seen = np.zeros((nRuns, nObserved), dtype=int)
    hSeen = np.zeros((nRuns, nH), dtype=int)
    hQueue = np.zeros((nRuns, nH), dtype=int)
    hWait = np.zeros((nRuns, nH))

    nextHorizon = np.zeros(nRuns, dtype=int)
    extended = np.append(horizons, np.inf)
    windowOk = True
    coherent = True

    nCustomers = nWarmup + nObserved
    for first in range(0, nCustomers, chunkSize):
        n = min(chunkSize, nCustomers - first)
        interArrivals = phSample(arrInit, arrGen, n * nRuns, rng).reshape(n, nRuns)
        services = phSample(serInit, serGen, n * nRuns, rng).reshape(n, nRuns)

        for i in range(n):
            customer = first + i
            arrival += interArrivals[i]
            oldest = starts[:, customer % windowSize]

            #fixed times passed since the previous arrival
            passed = arrival > extended[nextHorizon]
            while passed.any():
                r = rows[passed]
                h = extended[nextHorizon[r]]
                windowOk &= bool(np.all(oldest[r] <= h))
                busy = np.sum(free[r] > h[:, None], axis=1)
                waiting = np.sum(starts[r] > h[:, None], axis=1)
                hSeen[r, nextHorizon[r]] = busy + waiting
                hQueue[r, nextHorizon[r]] = waiting
                hWait[r, nextHorizon[r]] = np.maximum(0.0, np.min(free[r], axis=1) - h)
                nextHorizon[r] += 1
                passed = arrival > extended[nextHorizon]

            #observed customers
            if customer >= nWarmup:
                j = customer - nWarmup
                windowOk &= bool(np.all(oldest <= arrival))
                waited = np.maximum(0.0, np.min(free, axis=1) - arrival)
                busy = np.sum(free > arrival[:, None], axis=1)
                coherent &= bool(np.all((waited > 0.0) == (busy == servers)))
                wait[:, j] = waited
                service[:, j] = services[i]
                seen[:, j] = busy + np.sum(starts > arrival[:, None], axis=1)

            #place the customer on the server that becomes free first
            server = np.argmin(free, axis=1)
            start = np.maximum(arrival, free[rows, server])
            free[rows, server] = start + services[i]
            starts[:, customer % windowSize] = start

    horizonsOk = bool(np.all(nextHorizon == nH))

    return wait, service, seen, hSeen, hQueue, hWait, windowOk, horizonsOk, coherent

def meanInterval(sample, level):
    #t-interval for the mean of the per-run values
    mean = np.mean(sample)
    halfWidth = t.ppf(0.5 * (1.0 + level), sample.size - 1) * np.std(sample, ddof=1) / np.sqrt(sample.size)
    return mean - halfWidth, mean + halfWidth

def chiSquareTest(frequencies, expected, level):
    #chi-square test of the per-run bin frequencies against the expected ones.
    #The covariance of the frequencies is estimated across the runs (Hotelling's
    #T-squared), since the observations within a run are dependent
    nSim, nBins = frequencies.shape
    dof = nBins - 1
    difference = np.mean(frequencies[:, :dof], axis=0) - expected[:dof]
    covariance = np.atleast_2d(np.cov(frequencies[:, :dof], rowvar=False))
    tSquared = nSim * float(difference @ np.linalg.solve(covariance, difference))
    statistic = tSquared * (nSim - dof) / (dof * (nSim - 1))
    critical = f.ppf(level, dof, nSim - dof)
    return statistic, critical, dof

def waitBins(mdl, waitType, conditionalMean):
    #bins of the waiting time: no wait, then intervals of the positive waiting time.
    #Bins below minBinProb are merged with the next (the tail with the previous)
    edges = np.concatenate(([0.0], waitBinEdges * conditionalMean, [np.inf]))
    tail = [scalar(mdl.waitDist(edge, type=waitType)) for edge in edges[:-1]] + [0.0]

    bins = [(-np.inf, 0.0, 1.0 - tail[0])]
    lower = 0
    for k in range(1, edges.size):
        prob = tail[lower] - tail[k]
        if prob >= minBinProb or k == edges.size - 1:
            bins.append((edges[lower], edges[k], prob))
            lower = k

    if len(bins) > 2 and bins[-1][2] < minBinProb:
        last = bins.pop()
        previous = bins.pop()
        bins.append((previous[0], last[1], previous[2] + last[2]))

    return bins

def numberBins(probs):
    #bins of the number of customers: values are joined until a bin holds
    #minBinProb, and the last bin holds the whole tail
    bins = []
    lower = 0
    accumulated = 0.0
    for k, prob in enumerate(probs):
        accumulated += prob
        remaining = 1.0 - np.sum(probs[:k + 1])
        if accumulated >= minBinProb and remaining >= minBinProb and len(bins) < maxBins - 1:
            bins.append((lower, k, accumulated))
            lower = k + 1
            accumulated = 0.0
        elif remaining < minBinProb:
            break
    bins.append((lower, np.inf, 1.0 - sum(b[2] for b in bins)))
    return bins

def binFrequencies(sample, bins, discrete):
    #proportion of each run's observations falling in each bin
    frequencies = np.zeros((sample.shape[0], len(bins)))
    for k, (lower, upper, _) in enumerate(bins):
        if discrete:
            inside = (sample >= lower) & (sample <= upper)
        else:
            inside = (sample > lower) & (sample <= upper)
        frequencies[:, k] = np.mean(inside, axis=1)
    return frequencies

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

def solverMetrics(case, label, mdl, points):
    #the means, the probabilities, waitDist at the points and probK up to twice the
    #number of servers, compared between the methods deriving Neuts' matrix and the
    #boundary probabilities
    values = [metric(case, label, "%s(type='%s')" % tuple(name.split()), getattr(mdl, name.split()[0]), type=name.split()[1]) for name in means]
    for name in ("probWait", "probEmpty"):
        for kind in ("actual", "virtual"):
            values.append(metric(case, label, "%s(type='%s')" % (name, kind), getattr(mdl, name), type=kind))
    for kind in ("actual", "virtual"):
        values += [metric(case, label, "waitDist(%g, type='%s')" % (point, kind), mdl.waitDist, point, type=kind) for point in points]
        values += [metric(case, label, "probK(%d, type='%s')" % (k, kind), mdl.probK, k, type=kind) for k in range(2 * mdl.queue.servers)]
    return np.array(values)

#--------------------------------
#   VALIDATION
#--------------------------------

for case, (label, arrInit, arrGen, serInit, serGen, servers, load) in enumerate(queues, start=1):

    if not isFeasible(arrInit, arrGen) or not isFeasible(serInit, serGen) or not 0.0 < load < 1.0:
        sys.exit("Validation test failed. Queue %d (%s) has infeasible parameters." % (case, label))

    rng = np.random.default_rng([seed, case])

    #Scale the arrivals to the load of the queue
    arrivalRate = load * servers / phMean(serInit, serGen)
    arrGen = arrGen * arrivalRate * phMean(arrInit, arrGen)

    #Create the model
    try:
        mdl = phph.model(arrInit, arrGen, serInit, serGen, servers)
    except Exception as error:
        sys.exit("Validation test failed. Queue %d (%s): phph.model raised %s: %s" % (case, label, type(error).__name__, error))

    theory = {name: metric(case, label, "%s(type='%s')" % tuple(name.split()), getattr(mdl, name.split()[0]), type=name.split()[1]) for name in means}
    theory.update({
        "probWait actual": metric(case, label, "probWait(type='actual')", mdl.probWait, type="actual"),
        "probWait virtual": metric(case, label, "probWait(type='virtual')", mdl.probWait, type="virtual"),
        "probEmpty actual": metric(case, label, "probEmpty(type='actual')", mdl.probEmpty, type="actual"),
        "probEmpty virtual": metric(case, label, "probEmpty(type='virtual')", mdl.probEmpty, type="virtual"),
        "waitMoment(2) actual": metric(case, label, "waitMoment(2, type='actual')", mdl.waitMoment, 2, type="actual"),
        "waitMoment(2) virtual": metric(case, label, "waitMoment(2, type='virtual')", mdl.waitMoment, 2, type="virtual"),
    })

    #The distribution observed by the customers must sum to one, P(K<C) + P(W>0) = 1
    total = sum(metric(case, label, "probK(%d, type='actual')" % k, mdl.probK, k, type="actual") for k in range(servers)) + theory["probWait actual"]
    if not abs(total - 1.0) <= tol:
        sys.exit("Validation test failed. Queue %d (%s): P(K<C) + P(W>0) observed by the customers is %.15g, not one." % (case, label, total))

    #The parameters of the waiting time distribution must define a phase-type distribution
    #whose initial distribution sums to probWait and whose mean is meanWaitingTime
    for waitType in ("actual", "virtual"):
        try:
            initDist, phGen = mdl.waitDistParameters(type=waitType)
        except Exception as error:
            sys.exit("Validation test failed. Queue %d (%s): waitDistParameters(type='%s') raised %s: %s" % (case, label, waitType, type(error).__name__, error))
        initDist = np.ravel(initDist)
        if not isFeasible(initDist / np.sum(initDist), phGen):
            sys.exit("Validation test failed. Queue %d (%s): waitDistParameters(type='%s') is not a phase-type distribution." % (case, label, waitType))
        expected = theory["probWait %s" % waitType]
        if not abs(np.sum(initDist) - expected) <= parameterTol * expected:
            sys.exit("Validation test failed. Queue %d (%s): the initial distribution of waitDistParameters(type='%s') sums to %.15g, not probWait %.15g." % (case, label, waitType, np.sum(initDist), expected))
        expected = theory["meanWaitingTime %s" % waitType]
        if not abs(phMean(initDist, phGen) - expected) <= parameterTol * expected:
            sys.exit("Validation test failed. Queue %d (%s): the mean of waitDistParameters(type='%s') is %.15g, not meanWaitingTime %.15g." % (case, label, waitType, phMean(initDist, phGen), expected))

    #The moments, the variance and the moment generating function of the waiting time
    #must agree between the methods asmussen and ramaswami. The decay rate of the
    #waiting time is -max Re(eig(G)), where G is its generator
    decayRate = -np.max(np.linalg.eigvals(mdl.waitDistParameters()[1]).real)
    for waitType in ("actual", "virtual"):
        conditional = theory["meanWaitingTime %s" % waitType] / theory["probWait %s" % waitType]
        calls = [("waitMoment(%d, type='%s'" % (k, waitType), mdl.waitMoment, (k,)) for k in momentOrders]
        calls += [("meanWaitingTime(type='%s'" % waitType, mdl.meanWaitingTime, ()),
                  ("varWaitingTime(type='%s'" % waitType, mdl.varWaitingTime, ())]
        calls += [("waitMGF(%.6g, type='%s'" % (point, waitType), mdl.waitMGF, (point,))
                  for point in [fraction * decayRate for fraction in mgfFractions] + [multiple / conditional for multiple in mgfMultiples]]
        for name, function, args in calls:
            values = [metric(case, label, "%s, method='%s')" % (name, method), function, *args, type=waitType, method=method) for method in ("asmussen", "ramaswami")]
            if not abs(values[1] - values[0]) <= methodTol * abs(values[0]):
                sys.exit("Validation test failed. Queue %d (%s): %s) differs by %.3g (relative) between methods 'asmussen' and 'ramaswami'." % (case, label, name, abs(values[1] - values[0]) / abs(values[0])))

    #Each of these methods must also work when it is the first one called on a new model,
    #before waitDist or waitDistParameters has derived anything, and print nothing. It
    #must give the same value as on the model above after waitDist, and so must waitDist
    #called afterwards on the new model, at E[W] and far in the tail, at 20 E[W|W>0]
    waitPoints = (theory["meanWaitingTime actual"], 20.0 * theory["meanWaitingTime actual"] / theory["probWait actual"])
    for method in ("asmussen", "ramaswami"):
        for waitType in ("actual", "virtual"):
            for name, args in (("meanWaitingTime", ()), ("varWaitingTime", ()), ("waitMoment", (3,)), ("waitMGF", (0.5 * decayRate,))):
                call = "%s(%stype='%s', method='%s')" % (name, "".join("%.6g, " % arg for arg in args), waitType, method)
                try:
                    mdlFirst = phph.model(arrInit, arrGen, serInit, serGen, servers)
                except Exception as error:
                    sys.exit("Validation test failed. Queue %d (%s): phph.model raised %s: %s" % (case, label, type(error).__name__, error))
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    first = metric(case, label, call, getattr(mdlFirst, name), *args, type=waitType, method=method)
                    firstWait = [metric(case, label, "waitDist(%.6g) after %s" % (waitPoint, call), mdlFirst.waitDist, waitPoint, type=waitType, method=method) for waitPoint in waitPoints]
                if output.getvalue() != "":
                    sys.exit("Validation test failed. Queue %d (%s): %s on a new model printed %r." % (case, label, call, output.getvalue()))
                waitValue = [metric(case, label, "waitDist(%.6g, type='%s', method='%s')" % (waitPoint, waitType, method), mdl.waitDist, waitPoint, type=waitType, method=method) for waitPoint in waitPoints]
                if first != metric(case, label, call, getattr(mdl, name), *args, type=waitType, method=method) or firstWait != waitValue:
                    sys.exit("Validation test failed. Queue %d (%s): %s, or waitDist after it, gives a different value when it is the first method called on a new model." % (case, label, call))

    #Simulate the queue
    horizons = phMean(arrInit, arrGen) * nWarmup * np.linspace(horizonStart, horizonEnd, nHorizons)
    wait, service, seen, hSeen, hQueue, hWait, windowOk, horizonsOk, coherent = simulateQueue(
        arrInit, arrGen, serInit, serGen, servers, horizons, rng)

    if not windowOk or not horizonsOk or not coherent:
        sys.exit("Validation test failed. Queue %d (%s): the simulation is incoherent (window %s, horizons %s, waiting %s)." % (case, label, windowOk, horizonsOk, coherent))

    #The response time of a Poisson arrival adds a service time to the virtual
    #waiting time, drawn from a random number generator of its own
    hService = phSample(serInit, serGen, nRuns * nHorizons, np.random.default_rng([seed, case, 1])).reshape(nRuns, nHorizons)

    #Means and probabilities: one value per run
    perRun = {
        "meanWaitingTime actual": np.mean(wait, axis=1),
        "meanWaitingTime virtual": np.mean(hWait, axis=1),
        "meanResponse actual": np.mean(wait + service, axis=1),
        "meanResponse virtual": np.mean(hWait + hService, axis=1),
        "meanOccupancy actual": np.mean(seen, axis=1),
        "meanOccupancy virtual": np.mean(hSeen, axis=1),
        "meanQueueLength actual": np.mean(np.maximum(seen - servers, 0), axis=1),
        "meanQueueLength virtual": np.mean(hQueue, axis=1),
        "waitMoment(2) actual": np.mean(wait**2, axis=1),
        "waitMoment(2) virtual": np.mean(hWait**2, axis=1),
        "probWait actual": np.mean(wait > 0.0, axis=1),
        "probWait virtual": np.mean(hSeen >= servers, axis=1),
        "probEmpty actual": np.mean(seen == 0, axis=1),
        "probEmpty virtual": np.mean(hSeen == 0, axis=1),
    }

    for name in means + secondMoments + probabilities:
        lower, upper = meanInterval(perRun[name], level)
        if not lower <= theory[name] <= upper:
            sys.exit("Validation test failed. Queue %d (%s): %s is %.6g, outside the confidence interval (%.6g, %.6g)." % (case, label, name, theory[name], lower, upper))

    #Waiting time distributions
    conditionalMean = theory["meanWaitingTime actual"] / theory["probWait actual"]

    #The methods of waitDist must agree at the bin edges
    points = np.concatenate(([0.0], waitBinEdges * conditionalMean))
    for waitType in ("actual", "virtual"):
        values = {}
        for method in waitMethods:
            values[method] = np.array([metric(case, label, "waitDist(%g, type='%s', method='%s')" % (point, waitType, method), mdl.waitDist, point, type=waitType, method=method) for point in points])
        for method in waitMethods[1:]:
            difference = np.max(np.abs(values[method] - values[waitMethods[0]]))
            if not difference <= methodTol:
                sys.exit("Validation test failed. Queue %d (%s): waitDist %s differs by %.3g between methods '%s' and '%s'." % (case, label, waitType, difference, waitMethods[0], method))
        #P(W>0) must equal probWait
        difference = abs(values[waitMethods[0]][0] - theory["probWait %s" % waitType])
        if not difference <= methodTol:
            sys.exit("Validation test failed. Queue %d (%s): waitDist(0, type='%s') differs by %.3g from probWait." % (case, label, waitType, difference))

    #The methods deriving Neuts' matrix and the boundary probabilities must agree
    #with the default
    defaultValues = solverMetrics(case, label, mdl, points)
    for neutsMethod, boundaryMethod in solverMethods:
        try:
            mdlSolver = phph.model(arrInit, arrGen, serInit, serGen, servers, neutsMethod=neutsMethod, boundaryMethod=boundaryMethod)
        except Exception as error:
            sys.exit("Validation test failed. Queue %d (%s): phph.model with neutsMethod='%s' and boundaryMethod='%s' raised %s: %s" % (case, label, neutsMethod, boundaryMethod, type(error).__name__, error))
        difference = np.max(np.abs(solverMetrics(case, label, mdlSolver, points) - defaultValues) / defaultValues)
        if not difference <= solverTol:
            sys.exit("Validation test failed. Queue %d (%s): the metrics differ by %.3g (relative) between the default methods and neutsMethod='%s', boundaryMethod='%s'." % (case, label, difference, neutsMethod, boundaryMethod))

    #Chi-square tests of the waiting time distributions (default method)
    for waitType, sample in (("actual", wait), ("virtual", hWait)):
        try:
            bins = waitBins(mdl, waitType, conditionalMean)
        except Exception as error:
            sys.exit("Validation test failed. Queue %d (%s): waitDist(type='%s') raised %s: %s" % (case, label, waitType, type(error).__name__, error))
        expected = np.array([b[2] for b in bins])
        if len(bins) < 3 or np.any(expected < minBinProb) or abs(np.sum(expected) - 1.0) > tol:
            sys.exit("Validation test failed. Queue %d (%s): the bins of waitDist %s are not valid (%s)." % (case, label, waitType, expected))
        statistic, critical, dof = chiSquareTest(binFrequencies(sample, bins, False), expected, level)
        if not statistic <= critical:
            sys.exit("Validation test failed. Queue %d (%s): waitDist %s fails the chi-square test (%.3f > %.3f, %d df)." % (case, label, waitType, statistic, critical, dof))

    #Distributions of the number of customers
    for kType, sample in (("actual", seen), ("virtual", hSeen)):
        probs = []
        while 1.0 - sum(probs) >= minBinProb * 1e-3 and len(probs) < 10000:
            probs.append(metric(case, label, "probK(%d, type='%s')" % (len(probs), kType), mdl.probK, len(probs), type=kType))
        bins = numberBins(np.array(probs))
        expected = np.array([b[2] for b in bins])
        if len(bins) < 3 or np.any(expected < minBinProb) or abs(np.sum(expected) - 1.0) > tol:
            sys.exit("Validation test failed. Queue %d (%s): the bins of probK %s are not valid (%s)." % (case, label, kType, expected))
        statistic, critical, dof = chiSquareTest(binFrequencies(sample, bins, True), expected, level)
        if not statistic <= critical:
            sys.exit("Validation test failed. Queue %d (%s): probK %s fails the chi-square test (%.3f > %.3f, %d df)." % (case, label, kType, statistic, critical, dof))

print("test_simulation passed!")

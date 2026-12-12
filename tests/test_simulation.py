# -*- coding: utf-8 -*-

"""
In this program, we evaluate ten PH/PH/C queues and validate the output by comparing it
with a simulation of the same queues. Means and probabilities are compared using t-intervals,
and the distributions of the waiting time and the number of customers using chi-square tests.
The agreement between the methods of phph is checked on the same queues in test_methods.
"""

#--------------------------------
#   PREAMPLE
#--------------------------------

import os
import sys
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
means = ("meanwaitingtime actual", "meanwaitingtime virtual", "meanresponse actual", "meanresponse virtual",
         "meanoccupancy actual", "meanoccupancy virtual", "meanqueuelength actual", "meanqueuelength virtual")
secondMoments = ("waitmoment(2) actual", "waitmoment(2) virtual")
probabilities = ("probwait actual", "probwait virtual", "probempty actual", "probempty virtual")
distributions = ("waitdist actual", "waitdist virtual", "probk actual", "probk virtual")

#Confidence level of each check
nChecks = len(queues) * (len(means) + len(secondMoments) + len(probabilities) + len(distributions))
level = 1.0 - significance / nChecks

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
    tail = [scalar(mdl.waitdist(edge, type=waitType)) for edge in edges[:-1]] + [0.0]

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
        sys.exit("Validation test failed. _queue %d (%s): %s raised %s: %s" % (case, label, name, type(error).__name__, error))
    if not np.isfinite(value):
        sys.exit("Validation test failed. _queue %d (%s): %s returned %r." % (case, label, name, value))
    return value

#--------------------------------
#   VALIDATION
#--------------------------------

for case, (label, arrInit, arrGen, serInit, serGen, servers, load) in enumerate(queues, start=1):

    if not isFeasible(arrInit, arrGen) or not isFeasible(serInit, serGen) or not 0.0 < load < 1.0:
        sys.exit("Validation test failed. _queue %d (%s) has infeasible parameters." % (case, label))

    rng = np.random.default_rng([seed, case])

    #Scale the arrivals to the load of the queue
    arrivalRate = load * servers / phMean(serInit, serGen)
    arrGen = arrGen * arrivalRate * phMean(arrInit, arrGen)

    #Create the model
    try:
        mdl = phph.model(arrInit, arrGen, serInit, serGen, servers)
    except Exception as error:
        sys.exit("Validation test failed. _queue %d (%s): phph.model raised %s: %s" % (case, label, type(error).__name__, error))

    theory = {name: metric(case, label, "%s(type='%s')" % tuple(name.split()), getattr(mdl, name.split()[0]), type=name.split()[1]) for name in means}
    theory.update({
        "probwait actual": metric(case, label, "probwait(type='actual')", mdl.probwait, type="actual"),
        "probwait virtual": metric(case, label, "probwait(type='virtual')", mdl.probwait, type="virtual"),
        "probempty actual": metric(case, label, "probempty(type='actual')", mdl.probempty, type="actual"),
        "probempty virtual": metric(case, label, "probempty(type='virtual')", mdl.probempty, type="virtual"),
        "waitmoment(2) actual": metric(case, label, "waitmoment(2, type='actual')", mdl.waitmoment, 2, type="actual"),
        "waitmoment(2) virtual": metric(case, label, "waitmoment(2, type='virtual')", mdl.waitmoment, 2, type="virtual"),
    })

    #Simulate the queue
    horizons = phMean(arrInit, arrGen) * nWarmup * np.linspace(horizonStart, horizonEnd, nHorizons)
    wait, service, seen, hSeen, hQueue, hWait, windowOk, horizonsOk, coherent = simulateQueue(
        arrInit, arrGen, serInit, serGen, servers, horizons, rng)

    if not windowOk or not horizonsOk or not coherent:
        sys.exit("Validation test failed. _queue %d (%s): the simulation is incoherent (window %s, horizons %s, waiting %s)." % (case, label, windowOk, horizonsOk, coherent))

    #The response time of a Poisson arrival adds a service time to the virtual
    #waiting time, drawn from a random number generator of its own
    hService = phSample(serInit, serGen, nRuns * nHorizons, np.random.default_rng([seed, case, 1])).reshape(nRuns, nHorizons)

    #Means and probabilities: one value per run
    perRun = {
        "meanwaitingtime actual": np.mean(wait, axis=1),
        "meanwaitingtime virtual": np.mean(hWait, axis=1),
        "meanresponse actual": np.mean(wait + service, axis=1),
        "meanresponse virtual": np.mean(hWait + hService, axis=1),
        "meanoccupancy actual": np.mean(seen, axis=1),
        "meanoccupancy virtual": np.mean(hSeen, axis=1),
        "meanqueuelength actual": np.mean(np.maximum(seen - servers, 0), axis=1),
        "meanqueuelength virtual": np.mean(hQueue, axis=1),
        "waitmoment(2) actual": np.mean(wait**2, axis=1),
        "waitmoment(2) virtual": np.mean(hWait**2, axis=1),
        "probwait actual": np.mean(wait > 0.0, axis=1),
        "probwait virtual": np.mean(hSeen >= servers, axis=1),
        "probempty actual": np.mean(seen == 0, axis=1),
        "probempty virtual": np.mean(hSeen == 0, axis=1),
    }

    for name in means + secondMoments + probabilities:
        lower, upper = meanInterval(perRun[name], level)
        if not lower <= theory[name] <= upper:
            sys.exit("Validation test failed. _queue %d (%s): %s is %.6g, outside the confidence interval (%.6g, %.6g)." % (case, label, name, theory[name], lower, upper))

    #Chi-square tests of the waiting time distributions (default method), with the
    #bins in units of E[W|W>0]
    conditionalMean = theory["meanwaitingtime actual"] / theory["probwait actual"]
    for waitType, sample in (("actual", wait), ("virtual", hWait)):
        try:
            bins = waitBins(mdl, waitType, conditionalMean)
        except Exception as error:
            sys.exit("Validation test failed. _queue %d (%s): waitdist(type='%s') raised %s: %s" % (case, label, waitType, type(error).__name__, error))
        expected = np.array([b[2] for b in bins])
        if len(bins) < 3 or np.any(expected < minBinProb) or abs(np.sum(expected) - 1.0) > tol:
            sys.exit("Validation test failed. _queue %d (%s): the bins of waitdist %s are not valid (%s)." % (case, label, waitType, expected))
        statistic, critical, dof = chiSquareTest(binFrequencies(sample, bins, False), expected, level)
        if not statistic <= critical:
            sys.exit("Validation test failed. _queue %d (%s): waitdist %s fails the chi-square test (%.3f > %.3f, %d df)." % (case, label, waitType, statistic, critical, dof))

    #Distributions of the number of customers
    for kType, sample in (("actual", seen), ("virtual", hSeen)):
        probs = []
        while 1.0 - sum(probs) >= minBinProb * 1e-3 and len(probs) < 10000:
            probs.append(metric(case, label, "probk(%d, type='%s')" % (len(probs), kType), mdl.probk, len(probs), type=kType))
        bins = numberBins(np.array(probs))
        expected = np.array([b[2] for b in bins])
        if len(bins) < 3 or np.any(expected < minBinProb) or abs(np.sum(expected) - 1.0) > tol:
            sys.exit("Validation test failed. _queue %d (%s): the bins of probk %s are not valid (%s)." % (case, label, kType, expected))
        statistic, critical, dof = chiSquareTest(binFrequencies(sample, bins, True), expected, level)
        if not statistic <= critical:
            sys.exit("Validation test failed. _queue %d (%s): probk %s fails the chi-square test (%.3f > %.3f, %d df)." % (case, label, kType, statistic, critical, dof))

print("test_simulation passed!")

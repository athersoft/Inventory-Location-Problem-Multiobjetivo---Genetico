import random
import multiprocessing
import os
from .solver import initWorker, solveWorker
from amplpy import AMPL

def dominates(f1, f2):
    strongDominance = f1[0] < f2[0] and f1[1] < f2[1]
    weakDominance = (f1[0] <= f2[0] and f1[1] < f2[1]) or (f1[0] < f2[0] and f1[1] <= f2[1])
    return strongDominance or weakDominance

def getParetoSolutions(pairs, chromes):
    n = len(pairs)
    domination = [0] * n
    
    for i in range(n):
        for j in range(n):
            if i != j:
                if dominates(pairs[j], pairs[i]):
                    domination[i] += 1
                    
    pareto = []
    chromosomes = []
    lowerNum = float('inf')
    
    vistos = set() 
    
    for i in range(n):
        costoActual = (pairs[i][0], pairs[i][1])
        
        if domination[i] == lowerNum:
            if costoActual not in vistos:
                pareto.append(pairs[i])
                chromosomes.append(chromes[i])
                vistos.add(costoActual)
                
        elif domination[i] < lowerNum:
            pareto = [pairs[i]]
            chromosomes = [chromes[i]]
            lowerNum = domination[i]
            vistos = {costoActual} 
            
    return pareto, chromosomes
        

def evaluatePopulation(currentPop, ampl, fitnessCache, totalSolverCalls):
    costs = []
    fixCosts = ampl.getParameter("F").getValues().toList()

    for ind in currentPop:
        chromKey = tuple(ind)
        if chromKey in fitnessCache:
            costs.append(fitnessCache[chromKey])
        else:
            totalSolverCalls += 1
            
            fixCmd = "".join([f"fix Z[{i}]:={x};" for i, x in enumerate(ind)])
            ampl.eval(fixCmd)
            
            ampl.solve()
            res = ampl.getValue("solve_result")
            
            if res == "solved" or res == "limit":
                cTransp = ampl.getValue("CostoTransp")
                cInfra = ampl.getValue("CostoInfra")

                demands = ampl.getVariable("D").getValues().toList()
                #print(demandas)

                for i in range(len(ind)):
                    if ind[i] == 1: 
                        demandaActual = demands[i][1]
                        
                        #Verificar si el cd actual está abierto y sin asignación
                        if demandaActual == 0: 
                            print(f"CD {i} con demanda 0.")
                            ind[i] = 0
                            cInfra -= fixCosts[i][1]
                chromKey = tuple(ind)
                        
            else:
                cTransp, cInfra = float('inf'), float('inf')
            
            # Guardar resultados
            fitnessCache[chromKey] = (cTransp, cInfra)
            costs.append((cTransp, cInfra))
            
    return costs, totalSolverCalls

def createChromosome(numCds):
    toOpen = random.randint(1, int(round(numCds*0.3)))
    chrom = []
    for i in range(numCds):
        chrom.append(0)
        
    positions = random.sample(range(numCds), toOpen)
    
    for pos in positions:
        chrom[pos] = 1
        
    return chrom

def tournamentSelection(population, fitnesses, k=2):
    selectedIndices = random.sample(range(len(population)), k)
    
    best_idx = selectedIndices[0]
    for i in range(1, k):
        curr_idx = selectedIndices[i]
        
        if dominates(fitnesses[curr_idx], fitnesses[best_idx]):
            best_idx = curr_idx
            
    return population[best_idx]

def crossover(parent1, parent2): #El crossover más básico
    point = random.randint(1, len(parent1) - 1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    return child1, child2

def mutate(chromosome, mutationRate=0.05): #Mutación básica
    newChrom = chromosome[:]
    for i in range(len(newChrom)):
        if random.random() < mutationRate:
            newChrom[i] = 1 - newChrom[i] 
    if sum(newChrom) == 0:
         newChrom[random.randint(0, len(newChrom) - 1)] = 1
    return newChrom

def geneticAlgorithm(modelCode, dataStr, numCds, popSize=20, generations=10, mutationRate=0.1, elitism=True, nJobs=2, licenseUuid=""):
    
    fitnessCache = {}
    totalSolverCalls = 0 
    paretoFront = []
    paretoHistory = []

    ampl = AMPL()
    ampl.eval("reset;")
    ampl.eval(modelCode)
    ampl.eval(dataStr)
    ampl.setOption("solver", "gurobi")
    ampl.setOption("gurobi_options", "outlev=0")
    ampl.setOption("presolve", 0)

    population = [createChromosome(numCds) for _ in range(popSize)]
    fitnesses, totalSolverCalls = evaluatePopulation(population, ampl, fitnessCache, totalSolverCalls)
    
    validFitness = []
    validPops = []
    for i in range(len(population)):
        if fitnesses[i][0] != float('inf'):
            validFitness.append(fitnesses[i])
            validPops.append(population[i])
    
    paretoCosts, paretoChroms = getParetoSolutions(validFitness, validPops)

    #Primer pareto
    paretoFront = []
    for i in range(len(paretoChroms)):
        chrom = paretoChroms[i]
        transportCost = paretoCosts[i][0]
        infraCost = paretoCosts[i][1]
        
        paretoFront.append((chrom, transportCost, infraCost))
        
    paretoHistory.append(paretoFront)

    #Ciclo principal
    for gen in range(generations):
        newPopulation = []
        
        for p in paretoFront:
            if len(newPopulation) < popSize:
                newPopulation.append(list(p[0]))
                
        while len(newPopulation) < popSize:
            p1 = tournamentSelection(population, fitnesses)
            p2 = tournamentSelection(population, fitnesses)
            
            c1, c2 = crossover(p1, p2)
            c1 = mutate(c1, mutationRate)
            c2 = mutate(c2, mutationRate)
            
            newPopulation.extend([c1, c2])
        
        population = newPopulation[:popSize]
        fitnesses, totalSolverCalls = evaluatePopulation(population, ampl, fitnessCache, totalSolverCalls)
        
        combinedChroms = []
        combinedFits = []

        for p in paretoFront:
            combinedChroms.append(p[0])
            combinedFits.append((p[1], p[2]))
        
        for i, ind in enumerate(population):
            if fitnesses[i][0] != float('inf'):
                combinedChroms.append(ind)
                combinedFits.append(fitnesses[i])
                
        paretoCosts, paretoChroms = getParetoSolutions(combinedFits, combinedChroms)
        
        paretoFront = []
        for i in range(len(paretoChroms)):
            chrom = paretoChroms[i]
            transportCost = paretoCosts[i][0]
            infraCost = paretoCosts[i][1]
            
            paretoFront.append((chrom, transportCost, infraCost))

        paretoHistory.append(paretoFront)
        
        #print(f"Gen {gen+1} | Evaluaciones: {totalSolverCalls} | Pareto: {len(paretoFront)}")
        
    return paretoFront, totalSolverCalls, paretoHistory
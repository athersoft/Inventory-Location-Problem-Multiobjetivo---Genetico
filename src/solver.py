import time
from amplpy import AMPL, ampl_notebook
import numpy as np

workerAmpl = None

def getEpsilon(currentInstance, mTransport, mInfrastructure, steps):
    #Puntos lexicográficos
    transportMin, aux = solveInstance(currentInstance, mTransport)
    aux, infraMax = solveInstance(currentInstance, mInfrastructure, transportMin)
    

    aux, infraMin = solveInstance(currentInstance, mInfrastructure)
    transportMax, aux = solveInstance(currentInstance, mTransport, infraMin)

    print(f"Punto X lexicográfico de infraestructura e inventario {transportMax}")
    print(f"Punto Y lexicográfico de infraestructura e inventario {infraMin}")
    print(f"Punto X lexicográfico de transporte: {transportMin}")
    print(f"Punto Y lexicográfico de transporte: {infraMax}")

    epsilonSteps = np.linspace(infraMin, infraMax, steps)
    print(epsilonSteps)

    paretoX = []
    paretoY = []

    for step in epsilonSteps:
        transportCost, infraCost = solveEpsilon(currentInstance, mTransport, step)
        if transportCost is not None:
            paretoX.append(transportCost)
            paretoY.append(infraCost)
    
    print(f"Pareto X: {paretoX}")
    print(f"Pareto Y: {paretoY}")

    return transportMin, transportMax,infraMin, infraMax, paretoX, paretoY

def solveInstance(instance, model, epsilon = 1e20):
    ampl = AMPL()
    ampl.eval("reset;")
    ampl.eval(model)
    ampl.eval(instance)
    ampl.param["epsilon"] = epsilon
    ampl.setOption("solver", "gurobi")
    ampl.option["gurobi_options"] = "NonConvex=2"
    ampl.solve()
    
    transp = ampl.getValue("CostoTransp")
    infra = ampl.getValue("CostoInfra")
    print(f"Cds abiertos: {ampl.getData("Z")} ")

    return transp, infra

def solveEpsilon(instance, model, epsilonValue):
    ampl = AMPL()
    ampl.eval("reset;")
    ampl.eval(model)
    ampl.eval(instance)
    ampl.param["epsilon"] = epsilonValue
    ampl.setOption("solver", "gurobi")
    
    ampl.setOption("gurobi_options", "outlev=0") 
    ampl.option["gurobi_options"] = "NonConvex=2 MIPGap=1e-8 FeasTol=1e-9 BarConvTol=1e-9"
    
    ampl.solve()
    
    solveResult = ampl.getValue("solve_result")
    if solveResult == "solved":
        transp = ampl.getValue("CostoTransp")
        infra = ampl.getValue("CostoInfra")
        return transp, infra
    return None, None


################Funciones para parelelizar, sin uso actualmente###################
def initWorker(modelFile, dataFile, licenseUuid, gurobiOptions):
    """Inicializa AMPL leyendo archivos físicos."""
    global workerAmpl
    try:
        # Intenta cargar licencia académica
        workerAmpl = ampl_notebook(modules=["gurobi"], license_uuid=licenseUuid)
    except:
        # Fallback local (usará HiGHS si no encuentra Gurobi o falla licencia)
        workerAmpl = AMPL()
    
    try:
        workerAmpl.read(modelFile)
        workerAmpl.readData(dataFile)
        
        # 1. Silenciar mensaje de éxito ("Optimal solution...")
        workerAmpl.setOption("solver_msg", 0)
        
        # Configuración del solver
        workerAmpl.setOption("solver", "gurobi")
        
        # 2. Asegurar que Gurobi no imprima log de iteraciones
        # Añadimos outlev=0 a las opciones que vienen de main
        full_gurobi_opts = f"{gurobiOptions} outlev=0"
        workerAmpl.option["gurobi_options"] = full_gurobi_opts
        
        workerAmpl.setOption("os_options", "outlev=0")
        
    except Exception as e:
        print(f"FATAL ERROR en initWorker: {e}")
        workerAmpl = None

def solveWorker(chromosome):
    """Resuelve un individuo."""
    global workerAmpl
    
    if workerAmpl is None:
        return float('inf'), 0.0
        
    if sum(chromosome) == 0:
        return float('inf'), 0.0
        
    try:
        # Fijar variables Z
        fixCommands = [f"fix Z[{i}] := {x};" for i, x in enumerate(chromosome)]
        workerAmpl.eval("".join(fixCommands))
        
        t0 = time.time()
        workerAmpl.solve()
        t1 = time.time()
        
        solveResult = workerAmpl.getValue("solve_result")
        
        if solveResult == "solved" or solveResult == "limit":
            objValue = workerAmpl.getObjective("TotalCost").value()
        else:
            objValue = float('inf')
            
        return objValue, (t1 - t0)
        
    except Exception as e:
        return float('inf'), 0.0
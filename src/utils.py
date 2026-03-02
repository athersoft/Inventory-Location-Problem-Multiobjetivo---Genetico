import requests
import re
import matplotlib.pyplot as plt

def download_data(url):
    print(f"Descargando archivo .dat desde Gist...")
    try:
        response = requests.get(url)
        response.raise_for_status()
        return response.text
    except Exception as e:
        print(f"Error descargando: {e}")
        return None

def parse_num_cds(ampl_data):
    match = re.search(r'set\s+I\s*:=\s*(.*?);', ampl_data, re.DOTALL | re.IGNORECASE)
    if match:
        content = match.group(1)
        cdList_ids = content.split()
        return len(cdList_ids)
    return 0

def plot_convergence(history):
    plt.figure(figsize=(10, 6))
    plt.plot(history, marker='o')
    plt.title("Convergencia GA Híbrido")
    plt.xlabel("Generación")
    plt.ylabel("Costo")
    plt.grid(True)
    plt.show()

def calcularHipervolumen(puntos, refX, refY):
    if len(puntos) == 0:
        return 0.0
        
    sortedPoints = sorted(puntos, key=lambda p: p[0])
    print(sortedPoints)
    hipervolumen = 0.0
    
    for i in range(len(sortedPoints)):
        xx = sortedPoints[i][0]
        yy = sortedPoints[i][1]
        
        if xx <= refX or yy <= refY:
            if i + 1 < len(sortedPoints):
                nextX = sortedPoints[i + 1][0]
            else:
                nextX = refX
                
            width = nextX - xx
            height = refY - yy
            
            area = width * height
            hipervolumen += area
        
    return hipervolumen

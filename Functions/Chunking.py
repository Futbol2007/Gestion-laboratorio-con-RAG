import re
from Functions.OperacionesVectoriales import distancia_cosenoidal
from Functions.Embedding import crear_vector_de_oracion

def __separacion_por_oraciones (texto :str):
    separacion_en_lista = re.split(r"[,.]", texto)
    return separacion_en_lista

def chunking_semantico (texto : str , tolerancia: float = 0.55):
    texto_dividido = __separacion_por_oraciones (texto)
    chunks = []
    oraciones = []
    actual = texto_dividido [0]
    oraciones.append (actual)
    chunks.append (crear_vector_de_oracion (actual))
    cambio = False
    actual_vector = crear_vector_de_oracion (actual)
    for i in range (1 , len (texto_dividido)):
        if cambio: 
            actual_vector = crear_vector_de_oracion (actual)
            cambio = False
        texto_dividido[i] = texto_dividido[i].strip()
        if texto_dividido[i]== "":
            continue
        visitado_vector = crear_vector_de_oracion (texto_dividido[i])
        if distancia_cosenoidal (actual_vector , visitado_vector) < tolerancia:
            if texto_dividido[i].count ("-") > 0:
                texto_dividido[i] = texto_dividido[i].replace ("-" , "").strip()
            actual = texto_dividido[i]
            oraciones.append (texto_dividido[i])
            chunks.append (visitado_vector)
            cambio = True
    return chunks , oraciones
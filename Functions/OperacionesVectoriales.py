def __multiplicar_vectores (vector_1 : list[float] , vector_2: list[float]):
    if len (vector_1) != len (vector_2):
        raise Exception ("Los vectores no son multiplicables")
    suma = 0
    for i in range (0 , len(vector_1)):
        suma += (vector_1[i] * vector_2[i])
    return suma

def __longitud_vector (vector: list[float]):
    suma = 0
    for i in range (0 , len(vector)):
        suma += (vector[i] * vector[i])
    return suma ** (1/2)

def distancia_cosenoidal (vector_1 : list[float] , vector_2: list[float]):
    multiplicacion = __multiplicar_vectores (vector_1 , vector_2)
    longitud = __longitud_vector (vector_1) * __longitud_vector (vector_2)
    return 1 - (multiplicacion / longitud)
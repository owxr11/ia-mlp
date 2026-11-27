from PIL import Image
from rembg import remove # type: ignore

# Cargar imagen
imagen = Image.open("mano_original.png")

#Quitar fondo verde
imagen = remove(imagen)

# Redimensionar la imagen
imagen = imagen.resize((30,20))

# Convertir a escala de grises
imagen = imagen.convert("L")

# Guardar imagen procesada
imagen.save("mano_procesada.png")

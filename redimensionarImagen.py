import os
import cv2

# === CONFIGURACIÓN ===
input_folder = "DATASETFINAL/Imagenes" 
output_folder = "dataset_cvat/images"
target_size = (256, 256)
output_ext = ".jpg"

# Crear carpeta de salida
os.makedirs(output_folder, exist_ok=True)

# Procesar imágenes
image_files = sorted([f for f in os.listdir(input_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
for i, filename in enumerate(image_files):
    img_path = os.path.join(input_folder, filename)
    img = cv2.imread(img_path)
    if img is None:
        print(f"⚠️ No se pudo leer {filename}, saltando...")
        continue

    # Redimensionar
    img_resized = cv2.resize(img, target_size)

    # Nuevo nombre
    new_name = f"pez_{i+1:04d}{output_ext}"
    output_path = os.path.join(output_folder, new_name)

    # Guardar
    cv2.imwrite(output_path, img_resized)

print(f"✅ {len(image_files)} imágenes procesadas y guardadas en {output_folder}")

import os
import shutil
from PIL import Image
count = 0
os.makedirs("/home/krave37/ml-projects/data/PetImages_broken/Cat", exist_ok=True)
os.makedirs("/home/krave37/ml-projects/data/PetImages_broken/Dog", exist_ok = True)
string_arr_dog = os.listdir("/home/krave37/ml-projects/data/PetImages/Dog")
string_arr_cat = os.listdir("/home/krave37/ml-projects/data/PetImages/Cat")
for i in string_arr_cat:
    if( ".jpg" in i):
        try:
            with Image.open(f"/home/krave37/ml-projects/data/PetImages/Cat/{i}") as img:
                img.convert("RGB")
        except Exception as e:
            count += 1
            print(f"failed: {i} ,No. {count} ", e)
            shutil.move(f"/home/krave37/ml-projects/data/PetImages/Cat/{i}","/home/krave37/ml-projects/data/PetImages_broken/Cat")
for i in string_arr_dog:
    if (".jpg" in i):
        try:
            with Image.open(f"/home/krave37/ml-projects/data/PetImages/Dog/{i}") as img:
                img.convert("RGB")
        except Exception as e:
            count += 1
            print(f"failed: {i} ,No. {count} ", e)
            shutil.move(f"/home/krave37/ml-projects/data/PetImages/Dog/{i}","/home/krave37/ml-projects/data/PetImages_broken/Dog")


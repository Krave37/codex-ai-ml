from torchvision import datasets
import numpy as np
from sklearn.model_selection import train_test_split

Results_path = "/home/krave37/ml-projects/codex-ai-ml/PS1/task_a/results/"

ds = datasets.ImageFolder("/home/krave37/ml-projects/data/PetImages")
items = np.arange(len(ds))
label_of_items = np.array(ds.targets)
print(len(ds.samples))

a, b = train_test_split(items, test_size = 0.2, stratify = label_of_items, random_state = 42)
new_label_of_items = label_of_items[b]
val, test = train_test_split(b, test_size = 0.5, stratify = new_label_of_items, random_state = 42)

np.save(Results_path + "split_train.npy", a)
np.save(Results_path + "split_val.npy", val)
np.save(Results_path + "split_test.npy", test)

print(len(a), len(val), len(test))
print(len(a[label_of_items[a] == 1]), len(val[label_of_items[val] == 1]), len(test[label_of_items[test] == 1]))

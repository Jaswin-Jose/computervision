import matplotlib.pyplot as plt
from dataloader import train_dataset
from imgloader import CLASS_NAMES

for image_batch, label_batch in train_dataset.take(2):
    first_image = image_batch[0]
    first_label = label_batch[0]

    plt.imshow(first_image.numpy())
    plt.title(f"Label: {CLASS_NAMES[first_label]}")
    plt.axis('off')
    plt.show()
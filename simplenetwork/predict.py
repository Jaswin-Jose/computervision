import numpy as np
import matplotlib.pyplot as plt
import math
from training import model
from dataloader import train_dataset
from imgloader import CLASS_NAMES

for images, labels in train_dataset.take(1):
    #Take one batch
    batch_predictions = model.predict(images)
    predicted_indicies = np.argmax(batch_predictions, axis = 1)

    num_images = images.shape[0]
    num_cols = 4

    num_rows = math.ceil(num_images/ num_cols)

    plt.figure(figsize = (12, 3*num_rows))

    for i in range(num_images):
        plt.subplot(num_rows, num_cols, i+1)
        plt.imshow(images[i].numpy())
        plt.axis('off')

        pred_class = CLASS_NAMES[predicted_indicies[i]]
        actual_class = CLASS_NAMES[labels[i].numpy()]

        plt.title(f"Pred: {pred_class}\nActual: {actual_class}", fontsize = 10)
    plt.tight_layout()
    plt.show()

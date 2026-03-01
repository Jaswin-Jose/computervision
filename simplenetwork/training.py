from linearmodel import model
from dataloader import train_dataset, test_dataset


EPOCHS = 10

history = model.fit(
    train_dataset,
    validation_data=test_dataset,
    epochs=EPOCHS
)
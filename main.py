from training import train_model
from testing import test_model, render_layer_output

# Make sure you have already downloaded the data mentioned in the README file.
train_model("./data/train_color", None, 10, 0.1, 2, "cnn_new")

# Puts to the test the final model.
test_model("./cnn_new_0.1_full.pt", "cnn_testing", "./data/test_color", None, 2)

# Renders the outputs of the layers.
render_layer_output("./cnn_new_0.1_full.pt", 2, "cnn_testing", "./data/train_color", 16)
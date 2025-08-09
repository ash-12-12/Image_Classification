import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import pandas as pd # Import pandas for the results table

# --- 1. Model Architecture Definition ---
# This class must be identical to the one you used for training.
class CNN_5(nn.Module):
    def __init__(self, out_1=32, out_2=64, out_3=128, fc_units=128, num_classes=10):
        super(CNN_5, self).__init__()

        # First Convolutional Layer
        self.cnn1 = nn.Conv2d(in_channels=3, out_channels=out_1, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_1)
        self.relu1 = nn.ReLU()

        # Second Convolutional Layer
        self.cnn2 = nn.Conv2d(in_channels=out_1, out_channels=out_1, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_1)
        self.relu2 = nn.ReLU()

        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(0.2)

        # Third Convolutional Layer
        self.cnn3 = nn.Conv2d(in_channels=out_1, out_channels=out_2, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(out_2)
        self.relu3 = nn.ReLU()

        # Fourth Convolutional Layer
        self.cnn4 = nn.Conv2d(in_channels=out_2, out_channels=out_2, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(out_2)
        self.relu4 = nn.ReLU()

        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout(0.3)

        # Fifth Convolutional Layer
        self.cnn5 = nn.Conv2d(in_channels=out_2, out_channels=out_3, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(out_3)
        self.relu5 = nn.ReLU()

        # Sixth Convolutional Layer
        self.cnn6 = nn.Conv2d(in_channels=out_3, out_channels=out_3, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(out_3)
        self.relu6 = nn.ReLU()

        self.maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout3 = nn.Dropout(0.4)

        # Fully Connected Layers
        self.fc1 = nn.Linear(out_3 * 4 * 4, fc_units)
        self.bn7 = nn.BatchNorm1d(fc_units)
        self.relu7 = nn.ReLU()
        self.dropout4 = nn.Dropout(0.5)

        self.fc2 = nn.Linear(fc_units, num_classes)

    def forward(self, x):
        x = self.cnn1(x)
        x = self.bn1(x)
        x = self.relu1(x)

        x = self.cnn2(x)
        x = self.bn2(x)
        x = self.relu2(x)

        x = self.maxpool1(x)
        x = self.dropout1(x)

        x = self.cnn3(x)
        x = self.bn3(x)
        x = self.relu3(x)

        x = self.cnn4(x)
        x = self.bn4(x)
        x = self.relu4(x)

        x = self.maxpool2(x)
        x = self.dropout2(x)

        x = self.cnn5(x)
        x = self.bn5(x)
        x = self.relu5(x)

        x = self.cnn6(x)
        x = self.bn6(x)
        x = self.relu6(x)

        x = self.maxpool3(x)
        x = self.dropout3(x)

        x = torch.flatten(x, start_dim=1)

        x = self.fc1(x)
        x = self.bn7(x)
        x = self.relu7(x)
        x = self.dropout4(x)

        x = self.fc2(x)
        return x

# --- 2. Constants and Helper Functions ---
# Class labels for CIFAR-10
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

# Define the transformation to preprocess the image
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])

@st.cache_resource
def load_model():
    """
    Loads the trained PyTorch model.
    Using st.cache_resource to cache the model loading.
    """
    model = CNN_5()
    model.load_state_dict(torch.load('cifar10_cnn_model.pt', map_location=torch.device('cpu')))
    model.eval()  # Set the model to evaluation mode
    return model

def predict_image(model, image):
    """
    Preprocesses an image and makes a prediction using the model.
    Returns all class probabilities.
    """
    image = image.convert("RGB")
    tensor_image = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(tensor_image)
    probabilities = torch.nn.functional.softmax(outputs, dim=1)
    
    # Return all probabilities as a NumPy array
    return probabilities.squeeze().numpy()

# --- 3. Streamlit UI Components ---
st.set_page_config(layout="wide")
st.title("CIFAR-10 Image Classifier 🚀")
st.markdown("### A Convolutional Neural Network deployed on Streamlit")

# Added a line to explicitly list the classes on the main page.
st.markdown(f"**Classes:** {', '.join(CLASSES)}")

# Create a sidebar for the file uploader
st.sidebar.header("Upload an Image")
uploaded_file = st.sidebar.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
st.sidebar.info("Supported classes: " + ", ".join(CLASSES))

# Load the model and show status
with st.spinner('Loading model...'):
    try:
        model = load_model()
        st.sidebar.success("Model loaded successfully!")
    except FileNotFoundError:
        st.error("Model file 'cifar10_cnn_model.pt' not found. Please make sure the model file is in the same directory.")
        st.stop()

# Main content area
if uploaded_file is None:
    st.info("Please upload an image using the sidebar to get a prediction.")
else:
    # Use columns for a clean layout
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded Image")
        image = Image.open(uploaded_file)
        st.image(image, use_column_width=True)

    with col2:
        st.subheader("Prediction Results")
        with st.spinner('Classifying image...'):
            probabilities = predict_image(model, image)
            
            # Get the top prediction and its confidence
            predicted_idx = np.argmax(probabilities)
            predicted_class = CLASSES[predicted_idx]
            confidence = probabilities[predicted_idx]

        st.success(f"**Prediction:** {predicted_class}")
        st.write(f"**Confidence:** {confidence:.2%}")
        
        # Display all class probabilities in a bar chart
        st.markdown("---")
        st.write("Confidence Scores for all classes:")
        
        df = pd.DataFrame({
            'Class': CLASSES,
            'Confidence': probabilities
        }).sort_values(by='Confidence', ascending=False)
        
        # Display a bar chart
        st.bar_chart(df.set_index('Class'))
        
        st.write("---")
        st.markdown("<sub>*Note: Predictions are based on the trained model.</sub>")

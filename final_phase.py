import numpy as np
import matplotlib.pyplot as plt

#Adding frequency
c=3e8   #speed of light in m/sec
fc=3e9  #carrier frequency (in GHz)
lambda_=c/fc    #wavelength

# Step 1:- Uniform linear array define krna  

M=8              # Number of Antenna Elements 
d=lambda_/2      # Distance between elements (lambda/2) 
def steering_vector(theta):
    """
    Function to compute the steering vector for a given angle theta.
    theta: Angle in degrees
    Returns: Steering vector as a numpy array 
    """
    theta_rad = np.deg2rad(theta)  
    n = np.arange(M)  # Element indices
    sv = np.exp(-1j * (2 * np.pi)/lambda_ * d * n * np.sin(theta_rad))  # Steering vector formula
    return sv  

# Step 3:- Desired signal modeling 

theta_signal=30 
ds_s=steering_vector(theta_signal)
print("Desired Signal Steering Vector:", ds_s)


# Number of time samples
N=200 

# Baseband desired signal (Any random)
s=np.random.randn(N) + 1j * np.random.randn(N) 

# Received signal at the array
received_signal=np.outer(ds_s,s) 
print("Received Signal Matrix Shape:", received_signal.shape)

# Step 4:- Interference signal modeling

# interference angles
theta_interf=-20 
a_i=steering_vector(theta_interf)
print("Interference Steering Vector:", a_i)
# Baseband interference signal
i=np.random.randn(N) + 1j * np.random.randn(N)         #generating any random interference signal

# Received interference signal at the receiver end
X_interf=0.8*np.outer(a_i,i)
# Step 5:- Noise modeling
noise=0.1*(np.random.randn(M,N) + 1j * np.random.randn(M,N))

print("Noise Matrix Shape:", noise.shape)
print("Received Interference Matrix Shape:", X_interf.shape)
print("Total Received Signal Matrix Shape:", received_signal.shape)
print("Desired Signal Shape:", received_signal.shape)
#Step 6:- for real signal
x_total=received_signal+X_interf+noise

#Step 7:- Creating covariance matrix (Now we need to put his inside loop for calculation of each samples)

# Step 8:- for Visualization by taking any one of the samples
signal = received_signal[:,10]
interference = X_interf[:, 10]
noise_snapshot = noise[:, 10]
total_snapshot=x_total[:,10]

#Step 9:- Dataset creation
fs=1e6              #sampling frequency (1GHz)
t=np.arange(N)/fs   #vector of time samples N
n_samples=3000      #dataset samples 
x_dataset=[]
y_dataset=[]
MVDR_dataset=[]

for i_d in range(n_samples):
        
        #Random angles generation
        sig_theta=np.random.uniform(-60,60)

        #Desired signal
        s = np.random.randn(N) + 1j*np.random.randn(N)

        #Interference signal for variable interferers
        n_interf=np.random.randint(1,3)
        x_inter=np.zeros((M,N),dtype=complex)
        for k in range(n_interf):
              interf_theta=np.random.uniform(-60,60)
              s_inter = np.random.randn(N) + 1j*np.random.randn(N)
              interf_power = np.random.uniform(0.5, 3.0)
              x_inter_steering=steering_vector(interf_theta)[:,None]
              x_inter+=x_inter_steering*s_inter*interf_power
              

        #Explicitly enahancing power
        signal_power = np.random.uniform(0.5, 2.0)
        noise_power  = np.random.uniform(0.01, 0.4) 

        #Applying steering vectors
        x_steering=steering_vector(sig_theta)[:,None] 
        x_sig=x_steering*s 

        #noise 
        noise_=0.1*(np.random.randn(M,N)+1j*np.random.randn(M,N)) 

        #final signals after power:-
        x_sig   *= signal_power 
        noise_  *= noise_power 

        #Received input signal
        x=x_sig+x_inter+noise_ 

        #MVDR weight calculation
        R=(x @ x.conj().T)/N       #covariance calculation
        R=R/ np.trace(R)           #Normalize covariance
        R_inv = np.linalg.pinv(R + 1e-6 * np.eye(M))
        numerator_sig=R_inv @ x_steering
        weight_MVDR=(numerator_sig)/(np.conj(x_steering).T @ numerator_sig)      #Formula for MVDR weight calculation of signal

        #Preparing input and output 
        x_input=np.stack((np.real(R),np.imag(R)),axis=-1)
       # y_output=np.stack([np.real(x_sig),np.imag(x_sig)],axis=-1)  
        
        #Cleaned signal
        y_output= np.concatenate((np.real(weight_MVDR),np.imag(weight_MVDR)))  #(2M,)
        y_output=y_output.flatten()

        x_dataset.append(x_input)
        y_dataset.append(y_output)
       # MVDR_dataset.append(y_MVDR)


x_dataset=np.array(x_dataset)
y_dataset=np.array(y_dataset)

#MVDR_dataset=np.array(MVDR_dataset)

print("Dataset created ")
print("X shape:- ",x_dataset.shape)
print("Y shape:- ",y_dataset.shape)
#print("MVDR dataset shape:- ",MVDR_dataset.shape)
print("MVDR beamforming weights :- ",weight_MVDR)

#Saving the dataset 
np.save('X_dataset.npy',x_dataset)
np.save('Y_dataset.npy',y_dataset)
#np.save('MVDR_dataset.npy',MVDR_dataset)


#Printing beamformed signal
print("\nMVDR weight Magnitude :- ",np.abs(weight_MVDR))
print("\nMVDR weight angle :- ",np.angle(weight_MVDR,deg=True))
#print("\nBeamformed signal :- ",MVDR_dataset)


# Desired signal plot
plt.figure()
plt.subplot(3,1,1)
plt.stem(np.abs(signal))
plt.xlabel("Antenna index")
plt.ylabel("Magnitude")
plt.title("Desired Signal")


# Interference plot

plt.subplot(3,1,2)
plt.stem(np.abs(interference))
plt.xlabel("Antenna index")
plt.ylabel("Magnitude")
plt.title("Interference Signal")


# Noise plot
plt.subplot(3,1,3)
plt.stem(np.abs(noise_snapshot))
plt.xlabel("Antenna index")
plt.ylabel("Magnitude")
plt.title("Noise")
plt.tight_layout()
plt.show()

# Combined plot
plt.figure()
plt.stem(np.abs(signal), markerfmt='bo', label='Signal')
plt.stem(np.abs(interference), markerfmt='rx', label='Interference') 
plt.stem(np.abs(noise_snapshot), markerfmt='g^', label='Noise')

plt.xlabel("Antenna index")
plt.ylabel("Magnitude")
plt.title("Signal vs Interference vs Noise")

plt.legend()
plt.show()

#Total plot
plt.figure()
plt.stem(np.abs(total_snapshot))
plt.xlabel("Antenna Index")
plt.ylabel("Magnitude")
plt.title("Total received signal ")
plt.legend()
plt.grid(True)
plt.show()

#Plotting covariance 
plt.figure()
plt.imshow(np.abs(R), cmap='viridis')   # dark colour= small values ,   bright colour=large values
plt.colorbar(label='Magnitude')
plt.title("Spatial Covariance Matrix |R|")
plt.xlabel("Antenna index")
plt.ylabel("Antenna index")
plt.show()

#Beam pattern :- the angle where the desired signal has to go shows a lower beamform showing reduced interference
angles = np.linspace(-90, 90, 361)  
#shows graph between these angles
response = []

for ang in angles:
    a = steering_vector(ang)
    response.append(np.abs(weight_MVDR.conj().T @ a))

response = np.array(response)

plt.figure()
plt.plot(angles, response)
plt.axvline(sig_theta, color='g', linestyle='--', label="Desired")
plt.xlabel("Angle (degrees)")
plt.ylabel("Array response")
plt.title("MVDR Spatial Spectrum")
plt.legend()
plt.grid(True)
plt.show()


'''

#plotting beamformed output
plt.figure()
plt.stem(np.abs(MVDR_dataset[0]),)
plt.title("MVDR Beamformed Output (Magnitude)")
plt.xlabel("Time sample")
plt.ylabel("Amplitude")
plt.grid(True)
plt.show()

'''

'''

# ------------------ CORRECTED DISCRETE SUPPRESSION CHECK ------------------

x_before = x[0, :]          # raw received signal (antenna 0)
y_after  = MVDR_dataset[0]  # MVDR output (beamformed)

n = np.arange(50)           # sample indices

plt.figure()

plt.stem(n, np.abs(x_before[:50]),
         linefmt='b-', markerfmt='bo', basefmt=" ",
         label="Before MVDR")

plt.stem(n, np.abs(y_after[:50]),
         linefmt='r-', markerfmt='ro', basefmt=" ",
         label="After MVDR")

plt.xlabel("Sample index (n)")
plt.ylabel("Magnitude")
plt.title("Discrete-Time Interference & Noise Suppression using MVDR")
plt.legend()
plt.grid(True)
plt.show()

'''
# PHASE 3: Neural Network based Adaptive Beamforming 

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Constants (SAME AS PHASE 1 & 2)
c = 3e8
fc = 3e9
lambda_ = c / fc
M = 8
d = lambda_ / 2

def steering_vector(theta):
    theta = np.deg2rad(theta)
    n = np.arange(M)
    return np.exp(-1j * (2*np.pi/lambda_) * d * n * np.sin(theta))
 
# Load Dataset

X = np.load("X_dataset.npy")   
#(samples, 8, 8, 2)
Y = np.load("Y_dataset.npy")   
# (samples, 16)

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

X_train = torch.tensor(X_train, dtype=torch.float32)
Y_train = torch.tensor(Y_train, dtype=torch.float32)
X_test  = torch.tensor(X_test,  dtype=torch.float32)
Y_test  = torch.tensor(Y_test,  dtype=torch.float32)

# Neural Network 

class BeamformingNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),               # 8×8×2 → 128
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 16)          # 8 real + 8 imag
        )

    def forward(self, x):
        return self.net(x)

model = BeamformingNN()


# Training Setup

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3) 

training_cycle = 50 
loss_history = []

for i in range(training_cycle):
    optimizer.zero_grad()
    y_pred = model(X_train)             #y prediction on the bais of x training
    loss = criterion(y_pred, Y_train)   #how wrong are predicted rates
    loss.backward()                     #finds gradient
    optimizer.step()

    loss_history.append(loss.item())

    if (i + 1) % 5 == 0:
        print(f"iteration [{i+1}/{training_cycle}] Loss: {loss.item():.4f}")
        
# Loss Curve

plt.figure()
plt.plot(loss_history)
plt.xlabel("iterations")
plt.ylabel("MSE Loss")
plt.title("Training Loss")
plt.grid(True)
plt.show()

# Testing
model.eval()
with torch.no_grad():
    Y_test_pred = model(X_test)


# Beam Pattern Comparison

idx = 0
w_mvdr = Y_test[idx].numpy() 
w_mvdr_c = w_mvdr[:M] + 1j*w_mvdr[M:]

w_nn = Y_test_pred[idx].numpy()
w_nn_c = w_nn[:M] + 1j*w_nn[M:]

angles = np.linspace(-90, 90, 361)
resp_mvdr = []
resp_nn = []

for ang in angles:
    a = steering_vector(ang)
    resp_mvdr.append(np.abs(w_mvdr_c.conj().T @ a))
    resp_nn.append(np.abs(w_nn_c.conj().T @ a))

plt.figure()
plt.plot(angles, resp_mvdr, label="MVDR (True)")
plt.plot(angles, resp_nn, '--', label="NN Predicted")
plt.xlabel("Angle (degrees)")
plt.ylabel("Array Response")
plt.title("Beam Pattern: MVDR vs Neural Network")
plt.legend()
plt.grid(True)
plt.show()
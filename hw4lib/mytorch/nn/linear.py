import numpy as np

class Linear:
    def __init__(self, in_features, out_features):
        """
        Initialize the weights and biases with zeros
        W shape: (out_features, in_features)
        b shape: (out_features,)  # Changed from (out_features, 1) to match PyTorch
        """
        # DO NOT MODIFY
        self.W = np.zeros((out_features, in_features))
        self.b = np.zeros(out_features)


    def init_weights(self, W, b):
        """
        Initialize the weights and biases with the given values.
        """
        # DO NOT MODIFY
        self.W = W
        self.b = b

    def forward(self, A):
        """
        :param A: Input to the linear layer with shape (*, in_features)
        :return: Output Z with shape (*, out_features)

        Handles arbitrary batch/leading dimensions like PyTorch.
        """
        # TODO: Implement forward pass
        # Store input for backward pass
        self.A = A

        self.ones = np.ones((self.A.shape[0],))
        # print("A shape:",A.shape)
        # print("W shape:",self.W.shape)
        # print("b shape:",self.b.shape)

        return A@self.W.T +self.b 

    def backward(self, dLdZ):
        """
        :param dLdZ: Gradient of loss wrt output Z (*, out_features)
        :return: Gradient of loss wrt input A (*, in_features)
        """
        # TODO: Implement backward pass
        # Compute gradients
        dLdZ_reshaped = dLdZ.reshape(-1,self.b.shape[0])
        A_reshaped = self.A.reshape(-1,self.W.shape[1])

        self.dLdW = dLdZ_reshaped.T@A_reshaped
        self.dLdb = np.sum(dLdZ_reshaped,axis=0)
        self.dLdA = dLdZ@self.W
        
        # Return gradient of loss wrt input
        return self.dLdA

Hand-Calculated Gradient Derivation

Given the loss function \(L = (w \cdot x + b - t)^2\) with parameters \(w = 1\), \(x = 2\), \(b = 0\), and \(t = 10\):
1. Compute the inner error term (\(u\)):
\(u=w\cdot x+b-t=(1)(2)+0-10=-8\)
2. Partial derivative with respect to \(w\) (Chain Rule):
\(\frac{\partial L}{\partial w}=2(w\cdot x+b-t)\cdot x=2(-8)\cdot 2=\mathbf{-32}\)
3. Partial derivative with respect to \(b\) (Chain Rule):
\(\frac{\partial L}{\partial b}=2(w\cdot x+b-t)\cdot 1=2(-8)\cdot 1=\mathbf{-16}\)




Explanation about : Dropout,BatchNorm,Early stopping

Dropout:Randomly sets a fraction of neuron activations to zero during each training step so the network cannot rely on any single feature detector.
This forces redundant, distributed representations across weights and significantly reduces overfitting on small datasets. 

BatchNorm (Batch Normalization):Normalizes layer inputs to zero mean and unit variance across each mini-batch before applying learned scale (\[\gamma \]⁠) and shift (\[\beta \]⁠) parameters.
It stabilizes internal covariate shift, smooths the optimization landscape, and allows faster training with higher learning rates.

 Early Stopping:Monitors validation loss during training and halts optimization once performance stops improving for a set number of epochs (patience).
 It acts as an implicit regulariser by stopping before the model begins memorizing noise in the training set.
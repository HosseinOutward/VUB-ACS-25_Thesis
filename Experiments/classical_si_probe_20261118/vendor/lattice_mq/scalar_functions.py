"""Unmodified downloaded MQ functions, extracted without demos or unused imports."""
import math
import random

def mq_encoder(x, epsilon, k):
    """
    [cite_start]Implements the Modulo Quantizer (MQ) encoder from Algorithm 2. [cite: 3]

    Args:
        x (float): The input real number to be quantized.
        epsilon (float): The lattice spacing parameter.
        k (int): The integer resolution parameter for the modulo operation.

    Returns:
        tuple[int, float]: A tuple containing:
            - w (int): The compressed integer message (tilde_z mod k).
            - tilde_z_val (float): The unbiased quantized value (epsilon * tilde_z).
    """
    # [cite_start]Step 1: Compute the indices of the two nearest lattice points [cite: 3]
    z_l = math.floor(x / epsilon)
    z_u = math.ceil(x / epsilon)

    # [cite_start]Step 2: Generate tilde_z through randomized unbiased quantization [cite: 3]
    # The probability 'p' ensures that E[epsilon * tilde_z] = x
    if z_l == z_u:
        tilde_z = z_l  # x is already on a lattice point
    else:
        p = (x / epsilon) - z_l
        if random.random() < p:
            tilde_z = z_u
        else:
            tilde_z = z_l
    
    # This is the high-resolution quantized value at the encoder
    tilde_z_val = epsilon * tilde_z

    # [cite_start]Step 3: Output the compressed message using the modulo operation [cite: 3]
    w = tilde_z % k
    return w, tilde_z_val

def mq_decoder(w, y, epsilon, k):
    """
    [cite_start]Implements the Modulo Quantizer (MQ) decoder from Algorithm 3. [cite: 3]

    Args:
        w (int): The compressed integer message from the encoder.
        y (float): The side information available at the decoder.
        epsilon (float): The lattice spacing parameter.
        k (int): The integer resolution parameter.

    Returns:
        float: The final reconstructed value.
    """
    # [cite_start]Step 1: Compute z_hat by finding the closest candidate to the side info y [cite: 3]
    # This solves the argmin problem: arg min |(z*k + w)*epsilon - y| over z in Z
    # which is equivalent to finding the integer z that is closest to:
    # (y/epsilon - w) / k
    z_hat = round((y / epsilon - w) / k)

    # [cite_start]Step 2: Reconstruct the integer index and output the final value [cite: 3]
    tilde_z_reconstructed = z_hat * k + w
    q_val = tilde_z_reconstructed * epsilon
    return q_val


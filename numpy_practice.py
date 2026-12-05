import numpy as np

# Customer monthly charges
charges = np.array([1500, 2000, 1200, 2500, 1800])

print("Customer Charges:", charges)

print("Total Charges:", np.sum(charges))

print("Average Charges:", np.mean(charges))

print("Maximum Charges:", np.max(charges))

print("Minimum Charges:", np.min(charges))
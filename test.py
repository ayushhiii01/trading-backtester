import numpy as np
import matplotlib.pyplot as plt

# Data points
masses_g = np.array([20, 40, 60, 80, 100])
masses_kg = masses_g / 1000.0
g = 9.8
weights_N = masses_kg * g

total_length_cm = np.array([13.2, 14.6, 16.2, 17.5, 18.9])
initial_length_cm = 11.6
extension_cm = total_length_cm - initial_length_cm
extension_m = extension_cm / 100.0

# Linear fit
slope, intercept = np.polyfit(extension_m, weights_N, 1)

plt.figure(figsize=(9, 6), dpi=300)
plt.scatter(extension_m, weights_N, color='#1f77b4', s=70, zorder=5, label='Experimental Data Points')
plt.plot(extension_m, slope * extension_m + intercept, color='#d62728', linestyle='--', linewidth=2, label=f'Best-Fit Line (Slope $k$ = {slope:.2f} N/m)')

# Draw slope triangle using points 1 and 5
x1, y1 = extension_m[0], weights_N[0]
x5, y5 = extension_m[4], weights_N[4]
plt.plot([x1, x5], [y1, y1], color='gray', linestyle=':', linewidth=1.5)
plt.plot([x5, x5], [y1, y5], color='gray', linestyle=':', linewidth=1.5)
plt.text((x1 + x5)/2, y1 - 0.04, f'$\\Delta x$ = {x5 - x1:.3f} m', fontsize=10, ha='center', color='black')
plt.text(x5 + 0.003, (y1 + y5)/2, f'$\\Delta W$ = {y5 - y1:.3f} N', fontsize=10, va='center', color='black')

plt.title('Weight vs. Spring Extension', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Spring Extension ($x = x_1 - x_0$) [m]', fontsize=12, labelpad=10)
plt.ylabel('Weight ($W = mg$) [N]', fontsize=12, labelpad=10)
plt.grid(True, which='both', linestyle='--', alpha=0.6)
plt.minorticks_on()
plt.legend(fontsize=11, loc='upper left')
plt.tight_layout()
plt.savefig('weight_vs_extension_detailed.png', dpi=300)
plt.close()
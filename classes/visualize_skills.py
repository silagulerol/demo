import matplotlib.pyplot as plt

# Data from your latest run
skills = ['SQL', 'AWS', 'PYTHON', 'MACHINE LEARNING', 'GO']
counts = [35, 28, 24, 22, 18]

# Create the bar chart
plt.figure(figsize=(10, 6))
bars = plt.bar(skills, counts, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])

# Add title and labels
plt.title('Top 5 Most In-Demand Skills', fontsize=16)
plt.xlabel('Skills', fontsize=12)
plt.ylabel('Mentions', fontsize=12)

# Add the specific numbers on top of each bar
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.5, int(yval), ha='center', va='bottom', fontsize=10)

# Show the plot
plt.show()
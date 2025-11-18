import matplotlib.pyplot as plt
import numpy as np


def generate_plot1():
    X = np.arange(-30, 31, 5)
    Acc = np.array([75.88, 76.17, 76.46, 76.32, 75.73, 75.44, 73.10, 69.74, 62.57, 46.64, 22.22, -12.43, -53.51])
    Corr = np.array([78.51, 79.39, 80.12, 80.99, 81.73, 82.89, 83.48, 84.65, 86.26, 86.99, 88.30, 89.04, 89.77])
    plt.plot(X, Acc, marker='o', label='Accuracy (%)')
    plt.plot(X, Corr, marker='s', label='Correctness (%)')
    plt.title('Model Insertion Penalty vs Accuracy and Correctness')
    plt.xlabel('Model Insertion Penalty (WIP)')
    plt.ylabel('Percentage (%)')
    plt.xticks(X)
    plt.ylim(0, 100)
    plt.grid(True)
    plt.legend()
    plt.savefig('plots/model_insertion_penalty_plot.png')
    # plt.show()


def generate_plot2():
    X = np.arange(-30, 31, 5)
    I = np.array([18,22,25,32,41,51,71,102,162,276,452,694,980])
    D = np.array([68,60,53,47,40,32,25,19,11,6,3,2,2])
    plt.plot(X, I, marker='o', label='I')
    plt.plot(X, D, marker='s', label='D')
    plt.plot(X, I + D, marker='^', label='I+ D')
    plt.title('Model Insertion Penalty vs Insertions (I) and Deletions (D)')
    plt.xlabel('Model Insertion Penalty (WIP)')
    plt.ylabel('Number of Errors')
    plt.xticks(X)
    plt.grid(True)
    plt.legend()
    plt.savefig('plots/model_insertion_penalty_errors_plot.png')
    # plt.show()

def generate_plot3():
    X = np.arange(2, 11, 2)
    Acc = np.array([81, 82.46, 82.46, 82.75, 82.75])
    plt.plot(X, Acc, marker='o', label='Accuracy (%)')
    plt.title('Number of Components (GMM) vs Accuracy (%)')
    plt.xlabel('number of Components')
    plt.ylabel('Accuracy(%)')
    plt.grid(True)
    plt.legend()
    plt.savefig('plots/nG_vs_acc.png')

def generate_plot4():
    Snr = np.array([-5, 0, 5, 10, 15, 20, 30])
    Acc = np.array([32.75, 45.61, 55.12, 65.79, 70.61, 72.08, 72.08])
    plt.plot(Snr, Acc, marker='o', label='Accuracy (%)')
    plt.title('SNR vs Accu (%)')
    plt.xlabel('SNR (dB)')
    plt.ylabel('Accuracy (%)')
    plt.ylim(0, 100)
    plt.grid(True)
    plt.legend()
    plt.savefig('plots/snr_vs_acc.png')

def generate_plot5():
    baseline = 65.35
    Acc = np.array([67.69, 71.78, 71.20, 71.20, 69.01])
    gain = Acc - baseline
    nc = np.array([2, 4, 6, 8, 10])
    plt.plot(nc, gain, marker='o', label='Gain in Accuracy')
    plt.title('Gain in Accuracy (%) noise added at +10dB vs Number of Components')
    plt.xlabel('Number of Components')
    plt.ylabel('Gain in Accuracy (%)')
    plt.ylim(0, 10)
    plt.grid(True)
    plt.legend()
    plt.savefig('plots/nc_vs_gain.png')



if __name__ == "__main__":
    generate_plot5()
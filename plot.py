# plot.py
import matplotlib.pyplot as plt
import pickle

with open('train_log.pkl', 'rb') as f:
    log = pickle.load(f)

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(log['train_losses'], label='Train')
plt.plot(log['val_losses'], label='Val')
plt.title('Loss')
plt.legend()
plt.subplot(1,2,2)
plt.plot(log['train_accs'], label='Train')
plt.plot(log['val_accs'], label='Val')
plt.title('Accuracy')
plt.legend()
plt.savefig('training_curves.png')
print('📈 Saved training_curves.png')

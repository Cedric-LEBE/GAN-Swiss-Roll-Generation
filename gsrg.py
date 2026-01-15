import torch
import torch.nn as nn
from torch.optim import Adam
import sklearn.datasets
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# Utilisation du GPU si disponible
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SR_Dataset(Dataset):
    def __init__(self):
        srx, sry = sklearn.datasets.make_swiss_roll(n_samples=10000, noise=0.3, random_state=None)
        srx = torch.tensor(srx, dtype=torch.float) / 10
        self.x_train = torch.cat((srx[:, 0].reshape(-1, 1), srx[:, 2].reshape(-1, 1)), 1)

    def __len__(self):
        return len(self.x_train)

    def __getitem__(self, idx):
        return self.x_train[idx]

    def get_data(self):
        return self.x_train


# Generator
class Generator(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=128, output_dim=2):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, z):
        return self.model(z)


# Discriminator
class Discriminator(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=128):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.model(x)


# Initialisation des modèles et optimisateurs
generator = Generator().to(device)
discriminator = Discriminator().to(device)

optim_g = Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
optim_d = Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

dataset = SR_Dataset()
dataloader = DataLoader(dataset, batch_size=128, shuffle=True)

# Entraînement
num_epochs = 5
for epoch in range(num_epochs):
    for real_samples in dataloader:
        real_samples = real_samples.to(device)
        batch_size = real_samples.size(0)

        # Génération des échantillons
        noise = torch.randn(batch_size, 2).to(device)
        fake_samples = generator(noise)

        # Entraînement du discriminateur
        optim_d.zero_grad()
        
        # Prédictions sur les vrais échantillons
        real_preds = discriminator(real_samples)
        real_loss = nn.BCELoss()(real_preds, torch.ones(batch_size, 1).to(device))
        
        # Prédictions sur les faux échantillons
        fake_preds = discriminator(fake_samples.detach())
        fake_loss = nn.BCELoss()(fake_preds, torch.zeros(batch_size, 1).to(device))
        
        # Loss totale du discriminateur
        loss_d = (real_loss + fake_loss) / 2
        loss_d.backward()
        optim_d.step()

        # Entraînement du générateur
        optim_g.zero_grad()
        
        # Génération de nouveaux échantillons
        noise = torch.randn(batch_size, 2).to(device)
        fake_samples = generator(noise)
        
        # Le générateur veut tromper le discriminateur
        fake_preds = discriminator(fake_samples)
        loss_g = nn.BCELoss()(fake_preds, torch.ones(batch_size, 1).to(device))
        loss_g.backward()
        optim_g.step()

    print(f"Epoch: {epoch} Loss D.: {loss_d}")
    print(f"Epoch: {epoch} Loss G.: {loss_g}")

# Validation
generator.eval()
noise_samples = torch.randn(1000, 2).to(device)
generated_samples = generator(noise_samples)

# Visualisation
generated_samples = generated_samples.cpu().detach().numpy()
plt.scatter(generated_samples[:, 0], generated_samples[:, 1], color='r')
plt.title('Generated Samples for Validation')
plt.show()

plt.hist2d(generated_samples[:, 0], generated_samples[:, 1], bins=100)
plt.title('Histogram of Generated Samples')
plt.show()

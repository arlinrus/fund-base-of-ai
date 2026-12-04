import mnist
from sklearn.model_selection import train_test_split
import numpy as np
from main import Encoder, Generator, Discriminator
from optimizers import SGD, Adam
from lose import binary_cross_entropy, mse_loss, mse_loss_d, kl
from visualizations import Visualizer


def train():
    mnist.datasets_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"

    images = np.concatenate((mnist.train_images(), mnist.test_images()), axis=0)
    labels = np.concatenate((mnist.train_labels(), mnist.test_labels()), axis=0)

    train_images, test_images, train_labels, test_labels = train_test_split(images, labels, test_size=0.3, train_size=0.7,random_state=42, stratify=labels)

    train_images = train_images.astype(np.float64) / 255.0
    test_images = test_images.astype(np.float64) / 255.0
    train_images = train_images.reshape(-1, 784)
    test_images = test_images.reshape(-1, 784)

    print("Train:", train_images.shape)
    print("Test:", test_images.shape)

    epochs = 100
    batch_size = 50
    lr_E = 0.0005
    lr_G = 0.001
    lr_D = 0.00001
    alpha = 1.0 # точно реконструкции изображени
    beta = 0.0005 # регкляризация латентного пространство
    gamma = 0.01 # насколько важно обмануть дискриминатор

    optimizer_E = Adam(lr=lr_E, beta1 = 0.9)
    optimizer_G = Adam(lr=lr_G, beta1 = 0.5)
    optimizer_D = Adam(lr=lr_D,  beta1=0.5)

    encoder = Encoder(input_size=784, hiden_size1=258, hiden_size2=128, latent_size=128)
    generator = Generator( latent_size=128, hidden_size1=128, hidden_size2=256, output_size=784)
    discriminator = Discriminator( input_size=784, hidden_size1=256, hidden_size2=128)

    params_E = [encoder.W1, encoder.b1, encoder.W2, encoder.b2, 
                encoder.W_mu, encoder.b_mu, encoder.W_logvar, encoder.b_logvar]
    params_G = [generator.W1, generator.b1, generator.W2, generator.b2,
                generator.W3, generator.b3]
    params_D = [discriminator.W1, discriminator.b1, discriminator.W2, discriminator.b2,
                discriminator.W3, discriminator.b3]

    history = {
        "discriminator": [],
        "generator": [],
        "encoder": [],
        "reconstruction": [],
        "kl": [],
        "adversarial": [],
        "d_real": [],
        "d_fake": [],
        "d_accuracy": []
    }

    print("Encoder:", type(optimizer_E).__name__, optimizer_E.lr)
    print("Generator:", type(optimizer_G).__name__, optimizer_G.lr)
    print("Discriminator:", type(optimizer_D).__name__, optimizer_D.lr)

    visualizer = Visualizer(train_images, train_labels, latent_size=128)
    plot_every = 5
    visualizer.snapshot(encoder, generator, discriminator, 0, history, alpha, beta, gamma)

    for epoch in range(epochs):
        indices = np.random.permutation(len(train_images))
        epoch_losses = {key: 0.0 for key in history}
        num_samples = 0

        for start in range(0, len(train_images), batch_size):
            batch_indices = indices[start:start + batch_size]
            x = train_images[batch_indices]
            B = x.shape[0]

            z, mu, logvar = encoder.forward(x)
            x_hat = generator.forward(z)

            # дискриминатор
            x_D = np.concatenate((x, x_hat), axis=0)
            y_real = np.ones((B, 1))
            y_fake = np.zeros((B, 1))
            y_D = np.concatenate((y_real, y_fake), axis=0)

            output_D = discriminator.forward(x_D)
            loss_D = binary_cross_entropy(y_D, output_D)

            epoch_losses["d_real"] += float(np.mean(output_D[:B])) * B
            epoch_losses["d_fake"] += float(np.mean(output_D[B:])) * B
            epoch_losses["d_accuracy"] += float(np.mean((output_D >= 0.5) == y_D)) * B

            _, *grads_D = discriminator.backward(y_D)
            optimizer_D.step(params_D, grads_D) # <- обновляем веса и

            # обучение генератора и энкодера
            output_fake = discriminator.forward(x_hat) # проходимся ещё раз, чтобы получить веса

            loss_rec = mse_loss(x, x_hat)
            loss_kl = kl(mu, logvar)
            loss_adv = binary_cross_entropy(y_real, output_fake)

            loss_G = alpha * loss_rec + gamma * loss_adv
            loss_E = loss_G + beta * loss_kl

            dx_rec = mse_loss_d(x, x_hat)
            # веса D не обновляются.
            dx_adv, *_ = discriminator.backward(y_real)
            dx_hat = alpha * dx_rec + gamma * dx_adv

            dz, *grads_G = generator.backward(dx_hat)
            grads_E = encoder.backward(dz, beta=beta)

            # сначала вычислены оба набора градиентов, затем обновляем веса
            optimizer_G.step(params_G, grads_G)
            optimizer_E.step(params_E, grads_E)

            epoch_losses["discriminator"] += loss_D * B
            epoch_losses["generator"] += loss_G * B
            epoch_losses["encoder"] += loss_E * B
            epoch_losses["reconstruction"] += loss_rec * B
            epoch_losses["kl"] += loss_kl * B
            epoch_losses["adversarial"] += loss_adv * B
            num_samples += B

        for key in history:
            history[key].append(float(epoch_losses[key] / num_samples))

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"D: {history['discriminator'][-1]:.6f} | "
            f"G: {history['generator'][-1]:.6f} | "
            f"E: {history['encoder'][-1]:.6f} | "
            f"MSE: {history['reconstruction'][-1]:.6f} | "
            f"KL: {history['kl'][-1]:.6f} | "
            f"ADV: {history['adversarial'][-1]:.6f}"
        )

        if epoch == 0 or (epoch + 1) % plot_every == 0 or epoch + 1 == epochs:
            visualizer.snapshot(encoder, generator, discriminator, epoch + 1,
                                history, alpha, beta, gamma)

    test_loss = 0.0
    test_reconstructions = []

    for start in range(0, len(test_images), batch_size):
        x = test_images[start:start + batch_size]
        z, mu, logvar = encoder.forward(x)
        x_hat = generator.forward(mu)
        test_loss += mse_loss(x, x_hat) * x.shape[0]
        test_reconstructions.append(x_hat.copy())

    test_loss /= len(test_images)
    print("Test MSE:", test_loss)

    visualizer.test_results(test_images, np.concatenate(test_reconstructions, axis=0), test_labels)
    print("All visualizations saved to:", visualizer.run_dir)


if __name__ == "__main__":
    train()

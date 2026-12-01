"""CNN trainer with a true minimum training period before early stopping.

Isolated from legacy trainers to preserve already frozen experiment hashes.
"""
import numpy as np
import torch
from scripts.peak_rotation.run import predict_cnn

def train_cnn(model, x, y, ids, seed, device, settings):
    center = float(y[ids['train']].mean())
    scale = max(float(y[ids['train']].std()), 1e-8)
    targets = (y - center) / scale
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
    rng = np.random.default_rng(seed)
    history, best_loss, best_state, best_epoch, stale = [], float('inf'), None, None, 0
    for epoch in range(1, settings['epochs'] + 1):
        model.train()
        order = rng.permutation(ids['train'])
        total = 0.0
        for batch in np.array_split(order, max(1, int(np.ceil(len(order) / settings['batch_size'])))):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x[batch].to(device))
            target = torch.tensor(targets[batch], dtype=torch.float32, device=device)
            loss = torch.nn.functional.mse_loss(prediction, target)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite CNN loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss) * len(batch)
        validation = predict_cnn(model, x, ids['validation'], device, center, scale)
        validation_mse = float(np.mean((validation - y[ids['validation']]) ** 2))
        history.append(dict(epoch=epoch, train_mse=total / len(order) * scale ** 2,
                            validation_mse=validation_mse))
        print(f'CNN epoch={epoch} validation_mse={validation_mse:.6f}', flush=True)
        if validation_mse < best_loss:
            best_loss, best_epoch, stale = validation_mse, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            # Do not accumulate patience during the mandatory warm-up. Some
            # CNN fits remain on an initial plateau for 30--45 epochs.
            if epoch >= settings.get('min_epochs', 0):
                stale += 1
            if epoch >= settings.get('min_epochs', 0) and stale >= settings['patience']:
                break
    model.load_state_dict(best_state)
    return history, best_epoch, center, scale


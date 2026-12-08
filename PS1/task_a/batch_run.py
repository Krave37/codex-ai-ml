import torch


def run_batch(model, loader, loss_fn, optimizer = None):
    if optimizer is not None:
        training = True
    else:
        training = False
    model.train(training)

    total_loss = 0.0
    correct = 0
    seen = 0

    with torch.set_grad_enabled(training):
        for x, y in loader:
            x = x.to("cuda", non_blocking = True)
            y = y.to("cuda", non_blocking = True)
            y = y.float().unsqueeze(1)

            logits = model(x)
            loss = loss_fn(logits, y)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            batch_size = len(y)
            mean_loss_of_batch = loss.item()
            sum_loss_of_batch = mean_loss_of_batch * batch_size
            total_loss = total_loss + sum_loss_of_batch

            predicted_dog = logits > 0
            predicted_label = predicted_dog.float()
            is_correct = predicted_label == y
            number_correct = is_correct.sum().item()
            correct = correct + number_correct

            seen = seen + batch_size

    return total_loss / seen, correct / seen

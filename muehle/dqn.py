"""DQN learning step: TD targets from a target network, masked max, one SGD update."""
import torch
import torch.nn.functional as F


def compute_targets(target_net, batch: dict, gamma: float) -> torch.Tensor:
    """y = r + gamma * (1 - d) * max over LEGAL a' of Q(s', a'; w-).  Shape (batch,)."""
    with torch.no_grad():
        # TODO 1: Q-values of the target network for s'          -> (B, 624)
        q_next = target_net(batch['next_obs'])
        # TODO 2: illegal actions -> -inf (use batch["next_mask"])
        q_next = q_next.masked_fill(~batch["next_mask"], float("-inf"))
        # TODO 3: max over actions                                -> (B,)
        max_next = q_next.max(dim=1).values
        # TODO 4: finished games have NO legal action, so the max is -inf there.
        #         Replace it by 0 (otherwise 0 * -inf = NaN in the next line!)
        has_legal = batch["next_mask"].any(dim=1)
        # TODO 5: y = r + gamma * (1 - done) * max_next
        max_next = torch.where(has_legal, max_next, torch.zeros_like(max_next))
        return batch["reward"] + gamma * (1.0 - batch["done"]) * max_next


def dqn_update(net, target_net, optimizer, batch: dict, gamma: float = 0.99,
               max_grad_norm: float = 10.0) -> float:
    """One gradient step on a mini-batch. Returns the loss as a float."""
    # TODO 6: Q(s, a; w) for the action that was actually taken
    q_all = net(batch["obs"])                                          # (B, 624)
    q_sa = q_all.gather(1, batch["action"].unsqueeze(1)).squeeze(1)    # (B,)

    # TODO 7: TD target from the target network (no gradient)
    y = compute_targets(target_net, batch, gamma)                      # (B,)

    # TODO 8: Huber loss between prediction and target
    loss = F.smooth_l1_loss(q_sa, y)

    # TODO 9: one gradient step on w (target_net is not touched)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
    optimizer.step()

    # TODO 10
    return loss.item()


def sync_target(net, target_net) -> None:
    """Folie 29: 'after fixed no. of total steps: w- <- w'."""
    # TODO 11: copy the weights of net into target_net (hint: state_dict)
    target_net.load_state_dict(net.state_dict())
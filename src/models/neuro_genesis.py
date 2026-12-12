import torch


def get_phi(m, D, which_phi='performer', device=None):
    """Build a random feature map for tensors with last dimension ``D``."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device)

    generator = torch.Generator(device=device)
    generator.manual_seed(42)
    W = torch.randn((m, D), device=device, generator=generator)

    def project(x):
        if x.shape[-1] != D:
            raise ValueError(f"Expected feature dimension {D}, got {x.shape[-1]}")
        return torch.einsum('md,...d->...m', W, x)

    if which_phi == 'cosine':
        rand_b = torch.rand(m, device=device, generator=generator) * 2 * torch.pi

        def phi(x):
            norm_squared = torch.sum(x * x, dim=-1, keepdim=True)
            return torch.sqrt(torch.tensor(2.0 / m, device=device)) * torch.cos(project(x) + rand_b) * torch.exp(0.5 * norm_squared)

    elif which_phi == 'performer':
        scaling = torch.log(torch.tensor(m, dtype=torch.float32, device=device)) * -0.5

        def phi(x):
            norm_squared = torch.sum(x * x, dim=-1, keepdim=True)
            return torch.exp(scaling + project(x) - 0.5 * norm_squared)

    elif which_phi == 'linear':
        scaling = torch.log(torch.tensor(m, dtype=torch.float32, device=device)) * -0.5

        def phi(x):
            norm_squared = torch.sum(x * x, dim=-1, keepdim=True)
            h = scaling + project(x) - 0.5 * norm_squared
            return 1.0 + h

    elif which_phi == 'truncated_performer':
        scaling = torch.log(torch.tensor(m, dtype=torch.float32, device=device)) * -0.5

        def phi(x):
            norm_squared = torch.sum(x * x, dim=-1, keepdim=True)
            h = torch.exp(project(x))
            return torch.exp(scaling - 0.5 * norm_squared) * torch.clamp(h, min=0, max=150)

    elif which_phi == 'positive_cosine':
        rand_b = torch.rand(m, device=device, generator=generator) * 2 * torch.pi

        def phi(x):
            norm_squared = torch.sum(x * x, dim=-1, keepdim=True)
            scaling = torch.sqrt(torch.tensor(2.0 / (torch.pi * m), device=device)) * torch.exp(0.5 * norm_squared)
            return torch.clamp(scaling * torch.cos(project(x) + rand_b), min=0)

    elif which_phi == 'dima_sin':
        rand_b = torch.rand(m, device=device, generator=generator) * 2 * torch.pi

        def phi(x):
            norm_squared = torch.sum(x * x, dim=-1, keepdim=True)
            z = project(x) + rand_b
            clipped_sin = torch.where(z > torch.pi / 2, 1.0, torch.where(z < -torch.pi / 2, -1.0, torch.sin(z)))
            scaling = torch.sqrt(torch.tensor(2.0 / m, device=device)) * torch.exp(0.5 * norm_squared)
            return scaling * clipped_sin

    else:
        raise ValueError(f"Unknown phi type: {which_phi}")

    return phi


def get_astro_responses(query_layer, key_layer, nhead, phi):
    """Return random-feature attention scores for queries and keys."""
    del nhead  # kept for backward-compatible calls
    query_features = phi(query_layer)
    key_features = phi(key_layer)
    return torch.matmul(query_features, key_features.transpose(-1, -2))


def neurogenesis(head_size, query_layer, key_layer, nhead, phi='performer'):
    """Compute neurogenesis-style attention scores on the current device."""
    scale = head_size ** 0.25
    query_layer = query_layer / scale
    key_layer = key_layer / scale

    feature_map = get_phi(m=512, D=query_layer.shape[-1], which_phi=phi, device=query_layer.device)
    return get_astro_responses(query_layer, key_layer, nhead, feature_map)
"""Select zero-based positions in a loaded EEG recording."""

def epoch_count(value):
    if value == 'all':
        return value
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    if type(value) is not int or value < 1:
        raise ValueError('n_epochs must be a positive integer or all')
    return value


def selection(start_epoch=None, n_epochs=None, epoch_indices=None, *, available=None):
    if epoch_indices is not None:
        if start_epoch is not None or n_epochs is not None:
            raise ValueError('epoch_indices cannot be combined with start_epoch or n_epochs')
        if not isinstance(epoch_indices, (list, tuple)) or not epoch_indices:
            raise ValueError('epoch_indices must be a nonempty list')
        indices = list(epoch_indices)
        if any(type(i) is not int or i < 0 for i in indices) or len(set(indices)) != len(indices):
            raise ValueError('epoch_indices must be unique nonnegative integers')
    else:
        start = 0 if start_epoch is None else start_epoch
        count = epoch_count(1 if n_epochs is None else n_epochs)
        if type(start) is not int or start < 0:
            raise ValueError('start_epoch must be a nonnegative integer')
        if available is None:
            return None if count == 'all' else list(range(start, start + count))
        indices = list(range(start, available if count == 'all' else start + count))
    if available is not None and (not indices or max(indices) >= available):
        raise ValueError(f'Epoch selection outside available range [0, {available-1}]')
    return indices


def selection_options(d):
    start, count, indices = (d.get(k) for k in ('start_epoch','n_epochs','epoch_indices'))
    selection(start, count, indices)
    if indices is not None:
        return ['--epoch-indices', *indices], 'epochs_' + '-'.join(map(str, indices))
    start = 0 if start is None else start
    count = epoch_count(1 if count is None else count)
    return ['--start-epoch', start, '--n-epochs', count], f'epoch{start:02d}/epochs{count}'

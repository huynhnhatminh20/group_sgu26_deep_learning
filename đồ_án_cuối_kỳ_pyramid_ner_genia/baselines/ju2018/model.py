"""PyTorch translation of src/model/layered_model.py at the pinned reference."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .data import decode_bio


class LinearChainCRF(nn.Module):
    """Chainer CRF1d convention: transition[from_tag, to_tag], no BOS/EOS."""

    def __init__(self, id_to_tag):
        super().__init__()
        self.id_to_tag = list(id_to_tag)
        n_tags = len(id_to_tag)
        cost = torch.zeros(n_tags, n_tags)
        for source, left in enumerate(id_to_tag):
            left_prefix, _, left_type = left.partition("-")
            for target, right in enumerate(id_to_tag):
                right_prefix, _, right_type = right.partition("-")
                if right_prefix == "I" and (left_prefix == "O" or
                                            left_prefix in ("B", "I") and left_type != right_type):
                    cost[source, target] = -10000.0
        self.transitions = nn.Parameter(cost)

    def score(self, emissions, tags):
        positions = torch.arange(len(tags), device=emissions.device)
        value = emissions[positions, tags].sum()
        if len(tags) > 1:
            value = value + self.transitions[tags[:-1], tags[1:]].sum()
        return value

    def log_partition(self, emissions):
        alpha = emissions[0]
        for emission in emissions[1:]:
            alpha = torch.logsumexp(alpha[:, None] + self.transitions + emission[None, :], dim=0)
        return torch.logsumexp(alpha, dim=0)

    def loss(self, emissions, tags):
        if not emissions:
            raise ValueError("CRF batch cannot be empty")
        losses = [self.log_partition(x) - self.score(x, y) for x, y in zip(emissions, tags)]
        return torch.stack(losses).mean()

    def viterbi(self, emissions):
        score = emissions[0]
        backpointers = []
        for emission in emissions[1:]:
            candidates = score[:, None] + self.transitions
            best_score, best_previous = candidates.max(dim=0)
            score = best_score + emission
            backpointers.append(best_previous)
        tag = int(score.argmax().item())
        path = [tag]
        for pointers in reversed(backpointers):
            tag = int(pointers[tag].item())
            path.append(tag)
        return list(reversed(path))


@dataclass
class ModelConfig:
    word_dim: int = 200
    char_dim: int = 25
    dropout: float = 0.5


class JuLayeredBiLSTMCRF(nn.Module):
    """Shared character BiLSTM, word BiLSTM, projection and CRF across layers."""

    def __init__(self, n_words, n_chars, id_to_tag, max_layers, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        feature_dim = self.config.word_dim + 2 * self.config.char_dim
        if feature_dim % 2:
            raise ValueError("The source's bidirectional word LSTM needs an even feature size")
        self.max_layers = max_layers
        self.id_to_tag = list(id_to_tag)
        self.word_embedding = nn.Embedding(n_words, self.config.word_dim)
        self.char_embedding = nn.Embedding(n_chars, self.config.char_dim)
        self.char_lstm = nn.LSTM(self.config.char_dim, self.config.char_dim,
                                 batch_first=True, bidirectional=True)
        self.word_lstm = nn.LSTM(feature_dim, feature_dim // 2,
                                 batch_first=True, bidirectional=True)
        self.projection = nn.Linear(feature_dim, len(id_to_tag))
        self.crf = LinearChainCRF(id_to_tag)
        self._initialize_lstm(self.char_lstm)
        self._initialize_lstm(self.word_lstm)
        nn.init.normal_(self.projection.weight, mean=0.0,
                        std=1.0 / math.sqrt(feature_dim))
        nn.init.zeros_(self.projection.bias)
        self.word_embedding.weight.requires_grad_(False)

    @staticmethod
    def _initialize_lstm(lstm):
        for name, parameter in lstm.named_parameters():
            if "bias" in name:
                nn.init.zeros_(parameter)
                hidden = parameter.numel() // 4
                parameter.data[hidden:2 * hidden].fill_(1.0)
            elif "weight" in name:
                nn.init.normal_(parameter, mean=0.0,
                                std=1.0 / math.sqrt(parameter.shape[1]))

    @staticmethod
    def _run_lstm(lstm, sequences):
        lengths = [len(seq) for seq in sequences]
        padded = nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        packed = pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False)
        output, _ = lstm(packed)
        padded_output, _ = pad_packed_sequence(output, batch_first=True)
        return [padded_output[i, :length] for i, length in enumerate(lengths)]

    def _first_layer(self, batch):
        device = self.word_embedding.weight.device
        chars = [torch.tensor(chars, dtype=torch.long, device=device)
                 for sentence in batch for chars in sentence["chars"]]
        char_outputs = self._run_lstm(self.char_lstm,
                                      [self.char_embedding(chars) for chars in chars])
        # Chainer takes the output at the last character timestep, including
        # the backward component at that same timestep.
        char_vectors = torch.stack([states[-1] for states in char_outputs])
        sequences = []
        offset = 0
        for sentence in batch:
            n_words = len(sentence["words"])
            word_ids = torch.tensor(sentence["words"], dtype=torch.long, device=device)
            sequences.append(torch.cat((self.word_embedding(word_ids),
                                        char_vectors[offset:offset + n_words]), dim=-1))
            offset += n_words
        return sequences

    def forward(self, batch, compute_loss=True):
        if not batch:
            raise ValueError("Layered model batch cannot be empty")
        device = self.word_embedding.weight.device
        sequences = self._first_layer(batch)
        regions = [[(pos, pos + 1) for pos in range(len(sentence["words"]))]
                   for sentence in batch]
        predicted_entities = [set() for _ in batch]
        losses = []
        executed = 0
        for depth in range(self.max_layers):
            inputs = [F.dropout(seq, p=self.config.dropout, training=self.training)
                      for seq in sequences]
            context = self._run_lstm(self.word_lstm, inputs)
            emissions = [self.projection(states) for states in context]
            if compute_loss:
                gold = [torch.tensor([sentence["tags"][depth][start] for start, _ in mapping],
                                     dtype=torch.long, device=device)
                        for sentence, mapping in zip(batch, regions)]
                losses.append(self.crf.loss(emissions, gold))
            paths = [self.crf.viterbi(scores) for scores in emissions]
            next_sequences = []
            next_regions = []
            any_entity = False
            for sentence_index, (states, path, mapping) in enumerate(zip(context, paths, regions)):
                # Source correct_predict converts sentence-initial I to B.
                if path[0] % 2:
                    path[0] += 1
                expanded = []
                groups = []
                for position, (tag_id, (start, end)) in enumerate(zip(path, mapping)):
                    tag = self.id_to_tag[tag_id]
                    if tag_id:
                        any_entity = True
                    if tag.startswith("B-"):
                        expanded.extend([tag] + ["I-" + tag[2:]] * (end - start - 1))
                    else:
                        expanded.extend([tag] * (end - start))
                    if tag_id % 2 == 0 or position == 0:
                        groups.append([position])
                    else:
                        groups[-1].append(position)
                predicted_entities[sentence_index].update(decode_bio(expanded))
                next_sequences.append(torch.stack([states[group].mean(dim=0) for group in groups]))
                next_regions.append([(mapping[group[0]][0], mapping[group[-1]][1])
                                     for group in groups])
            executed += 1
            if not any_entity:
                break
            sequences, regions = next_sequences, next_regions
        loss = torch.stack(losses).sum() if losses else None
        return {"loss": loss, "entities": predicted_entities, "layers_executed": executed}

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from tqdm import tqdm
import math


class AttentionFusion1(nn.Module):
    def __init__(self, feature_trans=256, feature_input=256):
        super(AttentionFusion1, self).__init__()
        self.feature_input = feature_input
        self.feature_trans = feature_trans
        self.attention_scoring = nn.Linear(self.feature_input * 2, 1)
        self.linear_transform = nn.Linear(self.feature_input, self.feature_trans)

    def forward(self, z_combined):
        z_trans = self.linear_transform(z_combined)
        first_feature = z_trans[:, 0, :]
        first_feature_expanded = first_feature.unsqueeze(1).expand(-1, 7, -1)
        z_concat = torch.cat([first_feature_expanded, z_trans], dim=2)
        attention_scores = self.attention_scoring(z_concat).squeeze(-1)
        attention_weights = F.softmax(attention_scores, dim=1).unsqueeze(-1)
        z_weighted_sum = torch.sum(z_trans * attention_weights, dim=1)
        return z_weighted_sum


class VAE(nn.Module):
    def __init__(self, input_channels, latent_dim, out_channels):
        super(VAE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_channels, int(input_channels / 2)),
            nn.ReLU(),
            nn.Linear(int(input_channels / 2), latent_dim * 2)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, int(out_channels / 2)),
            nn.ReLU(),
            nn.Linear(int(out_channels / 2), out_channels)
        )
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x).chunk(2, -1)
        z = self.reparameterize(mu, logvar)
        return z, self.decoder(z), mu, logvar

    def vae_loss_function(self, recon_x, x, mu, logvar):
        MSE = F.mse_loss(recon_x, x, reduction='mean')
        KLD = -1 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return MSE + KLD

    def vae_kl_loss_only(self, mu, logvar):
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return KLD

    def vae_loss_function_batch_seperate(self, recon_x, x, mu, logvar):
        MSE = F.mse_loss(recon_x, x, reduction='none')
        MSE = MSE.view(recon_x.size(0), -1).mean(1)

        KLD = -1 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)

        return MSE + KLD


class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super(GraphConvolution, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / self.weight.size(1) ** 0.5
        self.weight.data.uniform_(-stdv, stdv)
        self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):
        support = input @ self.weight
        output = adj @ support
        return output + self.bias


class self_loop_attention_GCN(nn.Module):
    def __init__(self, nfeat, nhead, dropout=0.05, ratio=2):
        super(self_loop_attention_GCN, self).__init__()
        nhid = nfeat * ratio

        self.gc1 = GraphConvolution(nfeat, nhid)
        self.gc2 = GraphConvolution(nhid, nfeat)
        self.dropout = dropout

        self.nhead = nhead
        self.a = Parameter(torch.FloatTensor(nhead, nfeat, 1))
        self.reset_parameters()

    def laplacian_matrix(self, A, features):
        batch_size, num_nodes = features.shape[0], features.shape[1]
        D = torch.diag(A.sum(1))
        D_hat = D ** (-0.5)
        D_hat[torch.isinf(D_hat)] = 0

        I = torch.eye(num_nodes, device=A.device).unsqueeze(0).repeat(batch_size, 1, 1)
        D_hat = D_hat.unsqueeze(0).repeat(batch_size, 1, 1)

        expanded_features = torch.unsqueeze(features, 0)
        attention_scores = [F.softmax(torch.matmul(expanded_features, self.a[i]), dim=2) for i in range(self.nhead)]

        combined_attention_score = torch.mean(torch.cat(attention_scores, dim=0), dim=0)

        scores = combined_attention_score.squeeze(-1)
        enhanced_attention = torch.diag_embed(scores)

        return D_hat @ (A + enhanced_attention + I) @ D_hat

    def reset_parameters(self):
        if self.a is not None:
            stdv = 1. / self.a.size(1) ** 0.5
            self.a.data.uniform_(-stdv, stdv)

    def forward(self, adj, features_matrix):
        L_adj = self.laplacian_matrix(adj, features_matrix)
        x = F.relu(self.gc1(features_matrix, L_adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.gc2(x, L_adj)
        return x


class ExpVAE(nn.Module):
    def __init__(self, input_channels, latent_dim, out_channels):
        super(ExpVAE, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_channels, int(input_channels / 2)),
            nn.ReLU(),
            nn.Linear(int(input_channels / 2), latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, int(out_channels / 2)),
            nn.ReLU(),
            nn.Linear(int(out_channels / 2), out_channels)
        )
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def reparameterize_old(self, log_lambda):
        lambda_ = torch.exp(log_lambda)
        eps = torch.rand_like(lambda_)
        return -torch.log(1 - eps) / lambda_

    def reparameterize(self, log_lambda):
        lambda_ = torch.exp(log_lambda)
        eps = torch.rand_like(lambda_)
        z = -torch.log(1 - eps) / (lambda_ + 1e-8)
        return z

    def forward(self, x):
        log_lambda = self.encoder(x)
        z = self.reparameterize(log_lambda)
        return z, self.decoder(z), log_lambda

    def exp_kl_loss_old(self, log_lambda):
        lambda_ = torch.exp(log_lambda)
        KLD = torch.sum(log_lambda + 1 / lambda_ - 1)
        return KLD / 32

    def exp_kl_loss(self, log_lambda):
        lambda_ = torch.exp(log_lambda) + 1e-8
        KLD = torch.sum(log_lambda + 1 / lambda_ - 1)
        return KLD / 32

    def vae_loss_function(self, recon_x, x, log_lambda):
        MSE = F.mse_loss(recon_x, x, reduction='mean')
        KLD = self.exp_kl_loss(log_lambda)
        return MSE + KLD

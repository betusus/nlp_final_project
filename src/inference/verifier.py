from ..models.encoder import StyleEncoder

import torch 
import torch.nn as nn
import torch.nn.functional as F
class AuthorVerifier:
    def __init__(self, model_path, vocab_size, embed_dim, output_dim, device = "cuda"):
        self.device = device

        self.encoder = StyleEncoder(vocab_size, embed_dim, output_dim).to(device)
        print(f"Loading model: {model_path}")
        checkpoint = torch.load(model_path, map_location=device)
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        self.encoder.load_state_dict(state_dict)
        self.encoder.eval()
        self.profiles = {}
    
    def create_profiles(self, text_vectors, author_name):
        text_vectors = text_vectors.to(self.device)
        with torch.no_grad():
            embeddings= self.encoder(text_vectors)
            author_signature = torch.mean(embeddings, dim = 0)
            author_signature = F.normalize(author_signature, p=2, dim=0 )

        self.profiles[author_name] = author_signature
        print(f"Author profile created: {author_name}")

    def verify(self, text_vector, claimed_author, threshold=0.9):
        if claimed_author not in self.profiles:
            return False, float("inf")
        text_vector = text_vector.to(self.device).unsqueeze(0)
        with torch.inference_mode():
            incoming_emb =self.encoder(text_vector).to(self.device).squeeze(0)
            profile_emb = self.profiles[claimed_author]
            distance = torch.dist(incoming_emb, profile_emb, p=2).item()

            ## similariy = F.cosine_similarity(incoming_emb, profile_emb, dim=0).item()
        is_same_author = distance < threshold
        return is_same_author, distance
    
    def compare_texts(self, text_vec_1, text_vec_2,
                  dist_threshold=1.0,
                  sim_threshold=0.75):
        """
        İki metni doğrudan karşılaştırır.
        """

        text_vec_1 = text_vec_1.to(self.device).unsqueeze(0)
        text_vec_2 = text_vec_2.to(self.device).unsqueeze(0)

        with torch.inference_mode():
            emb1 = self.encoder(text_vec_1).squeeze(0)
            emb2 = self.encoder(text_vec_2).squeeze(0)

            distance = torch.dist(emb1, emb2, p=2).item()
            similarity = F.cosine_similarity(emb1, emb2, dim=0).item()
            similarity_percent = similarity * 100

        is_same_author = (
            distance < dist_threshold and similarity >= sim_threshold
        )

        return {
            "same_author": is_same_author,
            "distance": distance,
            "similarity": similarity,
            "similarity_percent": similarity_percent
        }


    
    
    if __name__ == "__main__":
        pass
import os
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from dotenv import load_dotenv


def main():

    load_dotenv(".env")
    load_dotenv(".secrets")

    openai_api_key = os.getenv("OPENAI_API_KEY")
    

    chroma_dir = os.path.join(os.path.dirname(__file__), "chroma_space")
    os.makedirs(chroma_dir, exist_ok=True)

    print(f"Using Chroma directory: {chroma_dir}")

    
    client = chromadb.PersistentClient(path=chroma_dir)

    
    embedding_fn = OpenAIEmbeddingFunction(
        api_key=openai_api_key,
        model_name="text-embedding-3-small",
    )


    existing_collections = [c.name for c in client.list_collections()]
    if "space_knowledge" in existing_collections:
        print("Existing 'space_knowledge' collection found. Deleting it...")
        client.delete_collection("space_knowledge")


    collection = client.create_collection(
        name="space_knowledge",
        embedding_function=embedding_fn,
    )
    print("Created fresh 'space_knowledge' collection.")


    docs = [
        
        (
            "Falcon 9",
            "Falcon 9 is a two-stage, partially reusable orbital launch vehicle "
            "developed and manufactured by SpaceX. It is designed to reliably "
            "transport satellites and spacecraft to orbit and has become one of the "
            "most frequently flown rockets in the world. The first stage is capable "
            "of landing and being reused on multiple missions."
        ),
        
        (
            "Falcon Heavy",
            "Falcon Heavy is a heavy-lift rocket developed by SpaceX. It consists "
            "of a strengthened Falcon 9 core with two additional Falcon 9 first "
            "stages as side boosters. Falcon Heavy can carry much larger payloads "
            "to orbit than Falcon 9 and is used for missions requiring higher "
            "performance, such as deep-space probes or very heavy satellites."
        ),
        
        (
            "Artemis Program",
            "The Artemis program is NASA's lunar exploration initiative aimed at "
            "returning humans to the Moon and establishing a sustainable presence. "
            "It includes missions such as Artemis I (uncrewed test flight), "
            "Artemis II (crewed lunar flyby), and Artemis III (planned crewed "
            "lunar landing). The program involves international partners and "
            "commercial providers."
        ),
        
        (
            "James Webb Space Telescope",
            "The James Webb Space Telescope (JWST) is a large infrared space "
            "observatory developed by NASA with contributions from ESA and CSA. "
            "Launched in 2021, JWST is designed to study the early universe, "
            "the formation of stars and galaxies, and the atmospheres of exoplanets "
            "using its powerful infrared instruments and segmented primary mirror."
        ),
        
        (
            "International Space Station",
            "The International Space Station (ISS) is a modular space station in "
            "low Earth orbit operated by a partnership of space agencies including "
            "NASA, Roscosmos, ESA, JAXA, and CSA. It serves as a microgravity "
            "laboratory for scientific research in areas such as biology, physics, "
            "astronomy, and Earth observation."
        ),
    ]

    titles = [title for title, _ in docs]
    documents = [text for _, text in docs]
    metadatas = [{"title": title} for title in titles]
    ids = [f"space-doc-{i}" for i in range(len(docs))]

    
    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids,
    )



if __name__ == "__main__":
    main()

def create_chunks(text,chunk_size = 500,overlap_Size= 100):
    
    if chunk_size<=0:
        raise ValueError("chunk size should be  >= 1")
    
    if overlap_Size<0 or overlap_Size>=chunk_size:
        raise ValueError("Overlap size can not be > size of chunk itself")
    
    chunks = []
    
    start = 0
    
    while(start<len(text)):
        end = start+chunk_size
        upto = min(end,len(text))
        chunk = text[start:upto]
        chunks.append(chunk)
        start+=chunk_size-overlap_Size
        
    return chunks
        
if __name__ == "__main__":

    chunks = create_chunks("Hi my name is abhishek i'm a second yr student @ klu i've pursued cse and currently looking for peace in my life",10,5)

    for chunk_number,chunk in enumerate(chunks):
        print("CHUNK NUMBER = ",chunk_number," =:= ",chunk)
        
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter

text = """Space exploration has led to incredible scientific discoveries. From landing on the Moon to exploring Mars, humanity continues to push the boundaries of what possible beyond our planet.
These missions have not only expanded our knowledge of the universe but have also contributed to advancements in technology here on Earth. Satellite communications, GPS, and even certain medical imaging techniques trace their roots back to space research.
However, space exploration is not without challenges. High costs, extreme radiation, and the vast distances between celestial bodies make deep space travel a complex endeavor. Despite these hurdles, international space agencies and private companies are actively developing reusable rockets, lunar habitats, and next-generation telescopes to prepare for the next era of cosmic discovery."""

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 0,
)

chunks = splitter.split_text(text)
print(len(chunks))
print(chunks)
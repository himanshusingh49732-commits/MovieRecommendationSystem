chunk_size = 50 * 1024 * 1024  # 50MB
with open('movie_data.pkl', 'rb') as f:
    part_num = 1
    while True:
        chunk = f.read(chunk_size)
        if not chunk:
            break
        with open(f'movie_data_part{part_num}.pkl', 'wb') as out:
            out.write(chunk)
        part_num += 1
print(f'Created {part_num-1} parts')
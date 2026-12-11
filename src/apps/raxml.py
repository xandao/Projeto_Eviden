from Bio import AlignIO

def get_mafft_info(args):
    """
    Lê um arquivo de alinhamento MAFFT e retorna o comprimento do
    alinhamento e o número de sequências.

    Parameters:
      args (tuple): Tupla com os parâmetros da função de obter as 
        informações do alinhamento MAFFT. Neste caso, somente precisamos
        do caminho para o arquivo de  alinhamento MAFFT.

    Retorna:
      dict: Um dicionário contendo o comprimento do alinhamento, na 
        chave 'Alignment length', e o número de sequências, na chave 
        'Number of sequences',  se nenhum erro ocorrer. Caso contrário,
        retorna None.
    """

    try:
        # Como temos um único argumento (os outros serão ignorados), 
        # o primeiro elemento da tupla args é o caminho para o arquivo 
        # de alinhamento MAFFT.
        file_path = args[0]

        # Le o alinhamento MAFFT usando o Biopython
        alignment = AlignIO.read(file_path, "fasta")

        # Obtém o comprimento do alinhamento e o número de sequências.
        alignment_length = alignment.get_alignment_length()

        # Obtém o número de sequências no alinhamento.
        num_seqs = len(alignment)

        # Cria um dicionário com as informações do alinhamento, ou seja, 
        # o comprimento do alinhamento, na chave 'Alignment length' e o 
        # número de sequências, na chave 'Number of sequences'.
        info_alignment = {
            "Alignment length": alignment_length,
            "Number of sequences": num_seqs
        }

        # Retorna o dicionário com as informações do alinhamento.
        return info_alignment

    # Trata exceções que podem ocorrer durante a leitura do arquivo de 
    # alinhamento.
    except Exception as e:
        # Imprime uma mensagem de erro caso ocorra algum problema ao ler
        # o arquivo de alinhamento.
        print(f"Error reading alignment file: {e}")
        return None
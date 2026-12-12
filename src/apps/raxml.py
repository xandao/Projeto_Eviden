from Bio import AlignIO
from pathlib import Path

def get_mafft_info(args, required_application_params):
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
      
      # Como todas as variáveis da aplicação definidas pelo usuário
      # estão armazenadas no objeto da classe NameSpace
      # required_application_params então, como antes, a função getattr
      # gerará uma exceção "KeyError" se args[0] não existir na tupla.
      # Neste caso, o valor retornado por getattr será o caminho completo
      # do arquivo para o qual desejamos obter as informações sobre o
      # alinhamento, passado pelo usuário. Geramos uma instância do 
      # objeto Path para poder acessar o arquivo, e armazena a
      # referência para essa instância em file_path.
      file_path = Path(getattr(required_application_params, args[0]))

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
          "Tamanho do alinhamento": alignment_length,
          "Número de genomas": num_seqs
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
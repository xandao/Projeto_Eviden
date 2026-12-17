from Bio import AlignIO
from pathlib import Path

EXTENSIONS = {
  ".fa": "fasta",
  ".fasta": "fasta",
  ".fna": "fasta",
  ".faa": "fasta",
  ".mafft": "fasta",
  ".phy": "phylip",
  ".phylip": "phylip",
}

def get_file_info(args, required_application_params):
  """
  Lê um arquivo de alinhamento de um dos tipos aceitos pelo RAxML, dos 
  possíveis cujas extensões são dados retorna o comprimento do 
  alinhamento e o número de sequências.

  Parameters:
      args (tuple): Tupla com os parâmetros da função de obter as 
      informações do alinhamento. Neste caso, somente precisamos do 
      caminho para o arquivo de  alinhamento.

  Retorna:
      dict: Um dicionário contendo o comprimento do alinhamento, na 
      chave 'Tamanho do alinhamento', e o número de sequências, na chave 
      'Numero de sequencias',  se nenhum erro ocorrer. Caso contrário,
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

      # Descobre a extensão, para escolher o tipo correto do arquivo do
      # RAxML que foi passado pelo usuário.
      file_extension = file_path.suffix

      # Verifica se o tipo do arquivo é um dos aceitos pelo RAxML. Para
      # que o tipo do arquivo seja válido, a sua extensão deve ser uma
      # das chaves do dicionário EXTENSIONS. Se for uma chave, a 
      # referência da chave é o tipo do alinhamento. Em caso contrário,
      # a função get do dicionário retornará o valor default None, 
      # para indicar que o tipo do arquivo é inválido.
      file_type = EXTENSIONS.get(file_extension, None)

      # Verifica se a extensão é valida, ou seja, diferente deo None.
      if file_type is not None:
          # Como o tipo do arquivo é válido, processa o arquivo com os 
          # alinhamentos usando o Biopython.
          alignment = AlignIO.read(file_path, file_type)

          # Obtém o comprimento do alinhamento e o número de sequências.
          alignment_length = alignment.get_alignment_length()

          # Obtém o número de sequências no alinhamento.
          num_seqs = len(alignment)

          # Cria um dicionário com as informações do alinhamento, ou 
          # seja, o comprimento do alinhamento, na chave 'Tamanho do
          # alinhamento' e o número de sequências, na chave 'Numero de 
          # sequencias'.
          info_alignment = {
              "Tamanho do alinhamento": alignment_length,
              "Numero de sequencias": num_seqs
          }

          # Retorna as informações sobre o arquivo de entrada do RAxML
          # com os alinhamentos.
          return info_alignment
      else:
        # Mostra uma mensagem informando ao usuário que o tipo do 
        # arquivo é desconhecido.
        print(f"❌ A extensão {file_extension} do arquivo {file_path} não é "
              "válida!")

        # Como o tipo é inválido, informamos o erro e retornamos None.
        return None

  # Trata exceções que podem ocorrer durante a leitura do arquivo de 
  # alinhamento.
  except Exception as e:
      # Imprime uma mensagem de erro caso ocorra algum problema ao ler
      # o arquivo de alinhamento.
      print("⚠️ Ocorreu um erro ao processar o arquivo com os alinhamentos!") 
      print(f"⚠️ Erro retornado pela exceção do python: {e}")
      print("❌ Por favor, reporte este erro ao administrador do sistema!")
      return None